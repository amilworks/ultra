package store

import (
	"context"
	"fmt"
	"maps"
	"strings"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgtype"
)

// Who may see a file or a folder, and what a list tells about a file. In all of this r is a file, c a folder, g a
// share grant of either, and @user_id with @org_id the reader.
const (
	resourceOwnedSQL   = `(r.owner_user_id = @user_id AND (COALESCE(r.owner_org_id, '') = '' OR r.owner_org_id = @org_id))`
	collectionOwnedSQL = `(c.owner_user_id = @user_id AND (COALESCE(c.owner_org_id, '') = '' OR c.owner_org_id = @org_id))`

	// A grant is for everybody, for one person (in one organization, if it names one), or for an organization.
	grantPublicSQL   = `g.grantee_user_id = '` + domain.PublicResourceGranteeUserID + `'`
	grantToReaderSQL = `(
      (g.grantee_user_id = @user_id AND g.grantee_user_id <> '' AND (COALESCE(g.grantee_org_id, '') = '' OR g.grantee_org_id = @org_id))
      OR (COALESCE(g.grantee_user_id, '') = '' AND g.grantee_org_id = @org_id AND g.grantee_org_id <> '')
    )`

	// A deleted file is only for its owner.
	resourceSharedSQL = `(r.status = 'active' AND EXISTS (
    SELECT 1 FROM control_resource_share_grants g
    WHERE g.resource_id = r.resource_id AND g.status = 'active' AND (` + grantPublicSQL + ` OR ` + grantToReaderSQL + `)
  ))`
	collectionSharedSQL = `EXISTS (
    SELECT 1 FROM control_resource_collection_share_grants g
    WHERE g.collection_id = c.collection_id AND g.status = 'active' AND g.role = 'read' AND (` + grantPublicSQL + ` OR ` + grantToReaderSQL + `)
  )`

	// The owner learns of everybody with whom a file is shared, and everybody else only of those shares that concern them.
	resourceShareSummarySQL = `SELECT
    CASE
      WHEN grants.public > 0 THEN 'public'
      WHEN ` + resourceOwnedSQL + ` AND grants.active > 0 THEN 'shared_by_me'
      WHEN NOT ` + resourceOwnedSQL + ` AND grants.to_reader > 0 THEN 'shared_with_me'
      ELSE 'private'
    END AS share_status,
    CASE
      WHEN grants.public > 0 THEN grants.public
      WHEN ` + resourceOwnedSQL + ` THEN grants.active
      ELSE grants.to_reader
    END AS active_grant_count,
    NOT ` + resourceOwnedSQL + ` AND grants.to_reader > 0 AS shared_with_me
  FROM (
    SELECT count(*) AS active,
      count(*) FILTER (WHERE ` + grantPublicSQL + `) AS public,
      count(*) FILTER (WHERE ` + grantToReaderSQL + `) AS to_reader
    FROM (
      SELECT DISTINCT COALESCE(g.grantee_user_id, '') AS grantee_user_id, COALESCE(g.grantee_org_id, '') AS grantee_org_id
      FROM control_resource_share_grants g
      WHERE g.resource_id = r.resource_id AND g.status = 'active'
    ) g
  ) grants`

	resourceColumns = `r.resource_id, r.owner_user_id, COALESCE(r.owner_org_id, ''), COALESCE(r.owner_role, ''),
  r.original_name, COALESCE(r.content_type, ''), r.size_bytes, COALESCE(r.sha256, ''),
  COALESCE(r.storage_uri, ''), COALESCE(r.storage_path, ''), r.source_type, r.resource_kind,
  COALESCE(r.source_uri, ''), COALESCE(r.project_id, ''), r.status, r.created_at, r.updated_at,
  r.deleted_at, r.retention_expires_at, r.metadata`
)

var sqlComparisons = map[string]string{"lt": "<", "lte": "<=", "eq": "=", "gte": ">=", "gt": ">"}

// resourceFilterSQL returns the conditions on a file r that a list asks for, with their values. It says the same as
// resourceMatchesFilter and adds how the file is shared. Texts are compared with strpos and not with LIKE, so that %
// and _ stand for themselves.
func resourceFilterSQL(input domain.ResourceListInput) (string, pgx.StrictNamedArgs) {
	args := pgx.StrictNamedArgs{"user_id": strings.TrimSpace(input.UserID), "org_id": strings.TrimSpace(input.OrgID)}
	value := func(v any) string {
		name := fmt.Sprintf("value_%d", len(args))
		args[name] = v
		return "@" + name
	}
	conditions := []string{`r.status = ` + value(resourceFilterStatus(input))}
	where := func(parts ...string) { conditions = append(conditions, strings.Join(parts, "")) }

	if kind := strings.TrimSpace(input.Kind); kind != "" {
		where(`r.resource_kind = `, value(kind))
	}
	if source := strings.TrimSpace(input.Source); source != "" {
		where(`r.source_type = `, value(source))
	}
	if projectID := strings.TrimSpace(input.ProjectID); projectID != "" {
		where(`r.project_id = `, value(projectID))
	}
	if !input.CreatedAfter.IsZero() {
		where(`r.created_at >= `, value(input.CreatedAfter))
	}
	if !input.CreatedBefore.IsZero() {
		where(`r.created_at <= `, value(input.CreatedBefore))
	}
	if tags := resourceTagKeys(input.Tags); len(tags) > 0 {
		where(`r.metadata->'tag_keys' ?& `, value(tags))
	}
	for _, descriptor := range resourceTagKeys(input.Descriptors) {
		text := value(descriptor)
		where(`(r.metadata->'tag_keys' ? `, text, ` OR EXISTS (
    SELECT 1
    FROM unnest(`, value(resourceDescriptorPaths), `::text[]) AS descriptor(path)
    CROSS JOIN LATERAL jsonb_path_query(r.metadata #> string_to_array(descriptor.path, '.'), '$[*]') AS element(value)
    WHERE r.metadata #> string_to_array(descriptor.path, '.') IS NOT NULL AND strpos(lower(element.value #>> '{}'), `, text, `) > 0
  ))`)
	}
	for _, wanted := range metadataConditions(input.MetadataFilters) {
		path := value(wanted.Path)
		text := `lower(r.metadata #>> ` + path + `)`
		number := `CASE WHEN ` + text + ` ~ '` + plainNumberPattern + `' THEN (` + text + `)::numeric END`
		switch wanted.Operator {
		case "exists":
			where(`r.metadata #> `, path, ` IS NOT NULL`)
		case "contains":
			where(`strpos(`, text, `, `, value(wanted.Text), `) > 0`)
		case "eq":
			where(`(`, text, ` = `, value(wanted.Text), ` OR `, number, ` = `, value(wanted.Number), `)`)
		default:
			where(number, ` `, sqlComparisons[wanted.Operator], ` `, value(wanted.Number))
		}
	}

	search := parseResourceSearchQuery(input.Query)
	if search.ResidualText != "" {
		words := value(search.ResidualText)
		where(`EXISTS (
    SELECT 1 FROM control_resource_search_documents d
    WHERE d.resource_id = r.resource_id AND (d.search_vector @@ plainto_tsquery('simple', `, words, `) OR strpos(d.search_text, `, words, `) > 0)
  )`)
	}
	whereFact := func(key string, comparison ...string) {
		where(`EXISTS (
    SELECT 1 FROM control_resource_search_facts f
    WHERE f.resource_id = r.resource_id AND f.owner_user_id = r.owner_user_id AND f.fact_key = `, value(key), ` AND `, strings.Join(comparison, ""), `
  )`)
	}
	for _, wanted := range search.NumericPredicates {
		whereFact(wanted.Key, `f.fact_number `, sqlComparisons[wanted.Op], ` `, value(wanted.Number))
	}
	for _, wanted := range search.TextPredicates {
		whereFact(wanted.Key, `f.fact_text = `, value(wanted.Text))
	}

	const shareStatus = `(SELECT summary.share_status FROM (` + resourceShareSummarySQL + `) summary)`
	switch sharing := strings.ToLower(strings.TrimSpace(input.Sharing)); sharing {
	case "", "all":
	case "shared":
		where(shareStatus, ` <> 'private'`)
	default:
		where(shareStatus, ` = `, value(sharing))
	}
	return strings.Join(conditions, "\n  AND "), args
}

// resourceList says which files a list is about. How they are filtered, and what is told about them, is the same for
// every list.
type resourceList struct {
	from    string   // where the file r comes from
	parts   []string // the files that the reader may see; no file is in two parts
	columns string   // what the order needs besides the file
	order   string
	args    pgx.StrictNamedArgs // the values that the list adds to those of the filter
}

func (s *PostgresStore) resourcePage(ctx context.Context, list resourceList, input domain.ResourceListInput) (domain.ResourceListPage, error) {
	filter, args := resourceFilterSQL(input)
	maps.Copy(args, list.args)
	files := func(columns string) string {
		parts := make([]string, len(list.parts))
		for index, part := range list.parts {
			parts[index] = `SELECT ` + columns + `
FROM ` + list.from + `
WHERE ` + part + `
  AND ` + filter
		}
		return strings.Join(parts, "\nUNION ALL\n")
	}
	// PostgreSQL plans each list for its own values. Which index is good depends on what is searched and on how many
	// files the reader has, and one plan for all of them takes several times as long.
	const planEachTime = pgx.QueryExecModeCacheDescribe
	page := domain.ResourceListPage{Limit: int(limit32(input.Limit, resourcePageSize)), Offset: int(offset32(input.Offset))}
	if err := s.pool.QueryRow(ctx, `SELECT count(*) FROM (
`+files(`r.resource_id`)+`
) files`, planEachTime, args).Scan(&page.TotalCount); err != nil {
		return domain.ResourceListPage{}, mapPgError(err)
	}
	args["limit"], args["offset"] = page.Limit, page.Offset
	rows, err := s.pool.Query(ctx, `
WITH page AS (
`+files(`r.*`+list.columns)+`
ORDER BY `+list.order+`
LIMIT @limit OFFSET @offset
)
SELECT `+resourceColumns+`, summary.share_status, summary.active_grant_count, summary.shared_with_me
FROM page r
CROSS JOIN LATERAL (`+resourceShareSummarySQL+`) summary
ORDER BY `+list.order, planEachTime, args)
	if err != nil {
		return domain.ResourceListPage{}, mapPgError(err)
	}
	page.Resources, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (domain.ResourceRecord, error) {
		var summary domain.ResourceShareSummary
		resource, err := scanResourceAnd(row, &summary.ShareStatus, &summary.ActiveGrantCount, &summary.SharedWithMe)
		summary.SharedByMe = summary.ShareStatus == "shared_by_me"
		summary.Public = summary.ShareStatus == "public"
		resource.ShareSummary = summary
		return resource, err
	})
	if err != nil {
		return domain.ResourceListPage{}, mapPgError(err)
	}
	return page, nil
}

// scanResource reads resourceColumns.
func scanResource(row scanner) (domain.ResourceRecord, error) {
	return scanResourceAnd(row)
}

// scanResourceAnd reads resourceColumns, and into others what the query returns after them.
func scanResourceAnd(row scanner, others ...any) (domain.ResourceRecord, error) {
	var resource domain.ResourceRecord
	var createdAt, updatedAt, deletedAt, retentionExpiresAt pgtype.Timestamptz
	var metadata []byte
	if err := row.Scan(append([]any{
		&resource.ResourceID, &resource.OwnerUserID, &resource.OwnerOrgID, &resource.OwnerRole,
		&resource.OriginalName, &resource.ContentType, &resource.SizeBytes, &resource.SHA256,
		&resource.StorageURI, &resource.StoragePath, &resource.SourceType, &resource.ResourceKind,
		&resource.SourceURI, &resource.ProjectID, &resource.Status, &createdAt, &updatedAt,
		&deletedAt, &retentionExpiresAt, &metadata,
	}, others...)...); err != nil {
		return domain.ResourceRecord{}, mapPgError(err)
	}
	resource.CreatedAt, resource.UpdatedAt = timeValue(createdAt), timeValue(updatedAt)
	resource.DeletedAt, resource.RetentionExpiresAt = timeValue(deletedAt), timeValue(retentionExpiresAt)
	resource.Metadata = jsonMap(metadata)
	return resourceWithNormalizedTags(resource), nil
}
