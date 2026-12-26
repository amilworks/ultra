package store

import (
	"strings"
	"testing"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

// bothLists returns what somebody finds with the same filter in the library and in a folder that holds the same files
// in the same order, and checks that it is the same.
func (c contract) bothLists(folder domain.ResourceCollectionRecord, reader someone, filter domain.ResourceListInput) domain.ResourceListPage {
	c.Helper()
	filter.UserID, filter.OrgID = reader.userID, reader.orgID
	library, err := c.store.ListResourcesForUser(c.Context(), filter)
	c.must(err)
	inFolder, err := c.store.ListResourcesForCollectionForUser(c.Context(), domain.ResourceCollectionResourceListInput{
		CollectionID: folder.CollectionID, UserID: filter.UserID, OrgID: filter.OrgID,
		Query: filter.Query, Kind: filter.Kind, Source: filter.Source, ProjectID: filter.ProjectID, Sharing: filter.Sharing,
		Tags: filter.Tags, Descriptors: filter.Descriptors, MetadataFilters: filter.MetadataFilters,
		CreatedAfter: filter.CreatedAfter, CreatedBefore: filter.CreatedBefore, Limit: filter.Limit, Offset: filter.Offset,
	})
	c.must(err)
	c.lists(idsOf(inFolder.Resources, fileID), idsOf(library.Resources, fileID)...)
	if inFolder.TotalCount != library.TotalCount {
		c.Fatalf("%d files in the folder, %d in the library", inFolder.TotalCount, library.TotalCount)
	}
	for index, file := range library.Resources {
		if other := inFolder.Resources[index]; other.ShareSummary != file.ShareSummary {
			c.Fatalf("share of %s: %+v in the folder, %+v in the library", file.OriginalName, other.ShareSummary, file.ShareSummary)
		}
	}
	return library
}

var filterContract = []contractCase{
	{"a filter finds the same files in the library and in a folder", func(c contract) {
		firstDay := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		owner, reader := newSomeone(), newSomeone()
		names := map[string]string{}
		var newestFirst []string
		for day, file := range []domain.UpsertResourceInput{
			{ResourceID: "plain", OriginalName: "Norm_old_008_72.nii.gz", ResourceKind: "file", Metadata: domain.JSONMap{"label": "NPH"}},
			{
				ResourceID: "old", OriginalName: "Norm_old_004_64yo.nii.gz", ResourceKind: "file", ProjectID: "shunt-study",
				Tags: []string{"NPH", "Under 70", "MRI"},
				Metadata: domain.JSONMap{
					"label": "NPH", "format": "nifti", "subject_age": 64.5, "image_header": domain.JSONMap{"width": 256},
					"acquisition": domain.JSONMap{
						"channels": []any{domain.JSONMap{"name": "DAPI"}, domain.JSONMap{"name": "GFP"}}, "voxel_mm": []float64{0.5, 1.25},
					},
					"scientific_descriptors": []any{"ventriculomegaly", "MRI cohort"},
					"data_agent": domain.JSONMap{
						"caption_resources": domain.JSONMap{"caption": "Brain with a deterministic metadata caption."},
						"extract_metadata":  domain.JSONMap{"descriptors": []any{"Evans index high"}},
					},
				},
			},
			{
				ResourceID: "oldest", OriginalName: "Norm_old_001_81yo.nii.gz", ResourceKind: "file", Tags: []string{"control", "MRI"},
				Metadata: domain.JSONMap{
					"label": "control", "format": "nifti", "subject_age": "81", "image_header": domain.JSONMap{"width": 512},
					"reviewed": false, "score": nil, "snr": "nan",
				},
			},
			{
				ResourceID: "young", OriginalName: "Norm_young_005_40yo.nii", ResourceKind: "file",
				Metadata: domain.JSONMap{"label": "NPH", "subject_age": 40},
			},
			{
				ResourceID: "photo", OriginalName: "prairie-camera.jpg", ResourceKind: "image", SourceType: "bisque_import",
				Metadata: domain.JSONMap{
					"exif": domain.JSONMap{"camera_model": "Sony A1", "focal_length_mm": 35}, "image_header": domain.JSONMap{"width": 2048},
				},
			},
			{ResourceID: "table", OriginalName: "yield_50%.csv", ResourceKind: "table", Metadata: domain.JSONMap{"yield": 2.5e-7}},
		} {
			name := file.ResourceID
			file.ResourceID, file.CreatedAt = "", firstDay.AddDate(0, 0, day)
			id := c.newFile(owner, file).ResourceID
			names[id] = name
			newestFirst = append([]string{id}, newestFirst...)
		}
		folder := c.newFolder(owner, domain.CreateResourceCollectionInput{})
		c.addFiles(folder, newestFirst...)
		c.shareFolder(folder, reader)

		metadata := func(filters ...string) domain.ResourceListInput {
			var input domain.ResourceListInput
			for _, filter := range filters {
				part := strings.SplitN(filter, " ", 3)
				input.MetadataFilters = append(input.MetadataFilters, domain.ResourceMetadataFilter{Path: part[0], Operator: part[1], Value: strings.Join(part[2:], "")})
			}
			return input
		}
		for _, filter := range []struct {
			asks domain.ResourceListInput
			want string
		}{
			{domain.ResourceListInput{}, "table photo young oldest old plain"},
			{domain.ResourceListInput{Kind: "image"}, "photo"},
			{domain.ResourceListInput{Source: "bisque_import"}, "photo"},
			{domain.ResourceListInput{ProjectID: "shunt-study"}, "old"},
			{domain.ResourceListInput{ProjectID: "shunt"}, ""},
			{domain.ResourceListInput{Kind: "file", Source: "upload", Query: "nph", ProjectID: "shunt-study"}, "old"},
			{domain.ResourceListInput{CreatedAfter: firstDay.AddDate(0, 0, 1), CreatedBefore: firstDay.AddDate(0, 0, 3)}, "young oldest old"},

			// Words: a part of any text, or all of them in any order. Names of properties are not searched.
			{domain.ResourceListInput{Query: " PRAIRIE "}, "photo"},
			{domain.ResourceListInput{Query: "nph"}, "young old plain"},
			{domain.ResourceListInput{Query: "under 70"}, "old"},
			{domain.ResourceListInput{Query: "deterministic metadata caption"}, "old"},
			{domain.ResourceListInput{Query: "caption brain"}, "old"},
			{domain.ResourceListInput{Query: "caption prairie"}, ""},
			{domain.ResourceListInput{Query: "caption_resources"}, ""},
			{domain.ResourceListInput{Query: "50%"}, "table"},
			{domain.ResourceListInput{Query: "y%d"}, ""},
			{domain.ResourceListInput{Query: "norm_old"}, "oldest old plain"},
			{domain.ResourceListInput{Query: "norm_o_d"}, ""},

			// Properties and kinds of files among the words.
			{domain.ResourceListInput{Query: "age > 60"}, "oldest old plain"},
			{domain.ResourceListInput{Query: "NPH age>60"}, "old plain"},
			{domain.ResourceListInput{Query: "age<50"}, "young"},
			{domain.ResourceListInput{Query: "subject_age: 64.5"}, "old"},
			{domain.ResourceListInput{Query: "*.nii.gz"}, "oldest old plain"},
			{domain.ResourceListInput{Query: "*.nii"}, "young oldest old plain"},
			{domain.ResourceListInput{Query: "*.nii width >= 500"}, "oldest"},
			{domain.ResourceListInput{Query: "width > 1000"}, "photo"},
			{domain.ResourceListInput{Query: "focal_length > 30"}, "photo"},
			{domain.ResourceListInput{Query: "yield < 0.1"}, "table"},
			{domain.ResourceListInput{Query: "snr > 1"}, ""},

			// Tags are whole, descriptors may be a part of a text.
			{domain.ResourceListInput{Tags: []string{"mri"}}, "oldest old"},
			{domain.ResourceListInput{Tags: []string{"nph", " under 70"}}, "old"},
			{domain.ResourceListInput{Tags: []string{"under"}}, ""},
			{domain.ResourceListInput{Descriptors: []string{"nph"}}, "young old plain"},
			{domain.ResourceListInput{Descriptors: []string{"Ventriculomegaly", "evans index"}}, "old"},
			{domain.ResourceListInput{Descriptors: []string{"ventriculomegaly", "evans index low"}}, ""},
			{domain.ResourceListInput{Descriptors: []string{"under"}}, ""},
			{domain.ResourceListInput{Descriptors: []string{"MRI cohort ventriculomegaly"}}, ""},

			{metadata("label eq nph", "format eq nifti", "subject_age lt 70"), "old"},
			{metadata("label contains ont"), "oldest"},
			{metadata("subject_age lt 64.6"), "young old"},
			{metadata("subject_age lte 64.5"), "young old"},
			{metadata("subject_age gt 64.4"), "oldest old"},
			{metadata("subject_age gte 81"), "oldest"},
			{metadata("subject_age eq 64.50"), "old"},
			{metadata("subject_age gt nan"), ""},
			{metadata("yield lt 0.001"), "table"},
			{metadata("yield eq 2.5e-7"), "table"},
			{metadata("snr gt 1"), ""},
			{metadata("reviewed eq false"), "oldest"},
			{metadata("score exists"), "oldest"},
			{metadata("score contains n"), ""},
			{metadata("exif.camera_model exists"), "photo"},
			{metadata("camera_model exists"), ""},
			{metadata("acquisition.channels.1.name eq gfp"), "old"},
			{metadata("acquisition.voxel_mm contains 1.25"), "old"},
			{metadata("label gt 5"), ""},
		} {
			for who, person := range map[string]someone{"owner": owner, "reader": reader} {
				page := c.bothLists(folder, person, filter.asks)
				got := idsOf(page.Resources, func(file domain.ResourceRecord) string { return names[file.ResourceID] })
				if strings.Join(got, " ") != filter.want || page.TotalCount != len(got) {
					c.Errorf("%+v for the %s: %v of %d, want %q", filter.asks, who, got, page.TotalCount, filter.want)
				}
			}
		}
		page := c.bothLists(folder, reader, domain.ResourceListInput{Query: "*.nii", Limit: 2, Offset: 1})
		c.lists(idsOf(page.Resources, fileID), newestFirst[3:5]...)
		if page.TotalCount != 4 || strings.Join(page.Resources[1].Tags, ", ") != "NPH, Under 70, MRI" {
			c.Fatalf("page = %+v", page)
		}
	}},

	{"a list says how each file is shared", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		folder := c.newFolder(owner, domain.CreateResourceCollectionInput{})
		ids, names := map[string]string{}, map[string]string{}
		for _, name := range []string{"private", "public", "shared"} {
			file := c.newFile(owner, domain.UpsertResourceInput{})
			ids[name], names[file.ResourceID] = file.ResourceID, name
		}
		c.addFiles(folder, ids["shared"], ids["public"], ids["private"])
		shares := c.shareFolder(folder, reader)
		revoke := func(grant domain.ResourceShareGrantRecord) {
			_, err := c.store.RevokeResourceShareGrant(c.Context(), domain.RevokeResourceShareGrantInput{
				ResourceID: grant.ResourceID, GrantID: grant.GrantID, OwnerUserID: owner.userID, OwnerOrgID: owner.orgID,
			})
			c.must(err)
		}
		for _, grant := range shares.ResourceGrants {
			if grant.ResourceID == ids["private"] {
				revoke(grant)
			}
		}
		public, err := c.store.CreateResourceShareGrant(c.Context(), domain.CreateResourceShareGrantInput{
			ResourceID: ids["public"], OwnerUserID: owner.userID, OwnerOrgID: owner.orgID, Public: true,
		})
		c.must(err)
		defer revoke(public)

		for _, list := range []struct {
			sharing          string
			toOwner, toOther string
		}{
			{"", "shared public private", "shared public"},
			{"all", "shared public private", "shared public"},
			{" Shared ", "shared public", "shared public"},
			{"private", "private", ""},
			{"shared_by_me", "shared", ""},
			{"shared_with_me", "", "shared"},
			{"public", "public", "public"},
			{"with nobody", "", ""},
		} {
			for person, want := range map[someone]string{owner: list.toOwner, reader: list.toOther} {
				page := c.bothLists(folder, person, domain.ResourceListInput{Sharing: list.sharing})
				got := idsOf(page.Resources, func(file domain.ResourceRecord) string { return names[file.ResourceID] })
				if strings.Join(got, " ") != want || page.TotalCount != len(got) {
					c.Errorf("%q of %+v: %v of %d, want %q", list.sharing, person, got, page.TotalCount, want)
				}
			}
		}
		for person, want := range map[someone]map[string]domain.ResourceShareSummary{
			owner: {
				"private": {ShareStatus: "private"},
				"public":  {ShareStatus: "public", ActiveGrantCount: 1, Public: true},
				"shared":  {ShareStatus: "shared_by_me", ActiveGrantCount: 1, SharedByMe: true},
			},
			reader: {
				"public": {ShareStatus: "public", ActiveGrantCount: 1, Public: true, SharedWithMe: true},
				"shared": {ShareStatus: "shared_with_me", ActiveGrantCount: 1, SharedWithMe: true},
			},
		} {
			for _, file := range c.bothLists(folder, person, domain.ResourceListInput{}).Resources {
				if name := names[file.ResourceID]; file.ShareSummary != want[name] {
					c.Errorf("%s file for %+v = %+v, want %+v", name, person, file.ShareSummary, want[name])
				}
			}
		}
	}},

	{"the trash can be searched like the library", func(c contract) {
		owner, reader := newSomeone(), newSomeone()
		file := c.newFile(owner, domain.UpsertResourceInput{OriginalName: "Norm_old_001_81yo.nii.gz"})
		c.shareFile(file, reader)
		c.deleteFile(file, time.Now())
		for _, query := range []string{"", "norm_old", "age > 60", "*.nii"} {
			trash := domain.ResourceListInput{Query: query, Status: domain.ResourceStatusDeleted}
			c.lists(c.library(owner, trash), file.ResourceID)
			c.lists(c.library(reader, trash))
			c.lists(c.library(owner, domain.ResourceListInput{Query: query}))
		}
	}},
}

func TestASearchTakesOnlySoManyProperties(t *testing.T) {
	t.Parallel()
	parsed := parseResourceSearchQuery(strings.Repeat("age>60 ", maxSearchPredicates+1) + strings.Repeat("*.nii ", maxSearchPredicates+1))
	if len(parsed.NumericPredicates) != maxSearchPredicates || len(parsed.TextPredicates) != maxSearchPredicates || parsed.ResidualText != "age>60 *.nii" {
		t.Fatalf("parsed = %d numbers, %d texts, words %q", len(parsed.NumericPredicates), len(parsed.TextPredicates), parsed.ResidualText)
	}
}
