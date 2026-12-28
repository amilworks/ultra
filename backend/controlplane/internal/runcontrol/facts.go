package runcontrol

import (
	"strings"
	"time"

	"github.com/amilworks/bisque-ultra/backend/controlplane/internal/domain"
)

type RuntimeFactsConfig struct {
	ProductName         string
	AppName             string
	AppVersion          string
	Environment         string
	PublicURL           string
	DefaultUserTimezone string
}

func normalizeRuntimeFactsConfig(config RuntimeFactsConfig) RuntimeFactsConfig {
	config.ProductName = strings.TrimSpace(config.ProductName)
	if config.ProductName == "" {
		config.ProductName = "Ultra"
	}
	config.AppName = strings.TrimSpace(config.AppName)
	if config.AppName == "" {
		config.AppName = "BisQue Ultra Control Plane"
	}
	config.AppVersion = strings.TrimSpace(config.AppVersion)
	if config.AppVersion == "" {
		config.AppVersion = "dev"
	}
	config.Environment = strings.TrimSpace(config.Environment)
	if config.Environment == "" {
		config.Environment = "development"
	}
	config.PublicURL = strings.TrimRight(strings.TrimSpace(config.PublicURL), "/")
	config.DefaultUserTimezone = strings.TrimSpace(config.DefaultUserTimezone)
	if config.DefaultUserTimezone == "" {
		config.DefaultUserTimezone = "UTC"
	}
	return config
}

func (s *Service) stampRuntimeFacts(metadata domain.JSONMap) {
	now := s.now()
	if now.IsZero() {
		now = domain.Now()
	}
	now = now.UTC()
	timezone, location := runtimeFactsTimezone(metadata, s.runtimeFacts.DefaultUserTimezone)
	metadata["runtime_facts"] = domain.JSONMap{
		"run_started_at":         now.Format(time.RFC3339Nano),
		"current_datetime_utc":   now.Format(time.RFC3339Nano),
		"current_date_utc":       now.Format("Monday, January 2, 2006"),
		"user_timezone":          timezone,
		"local_datetime":         now.In(location).Format("Monday, January 2, 2006 15:04:05 MST"),
		"product_name":           s.runtimeFacts.ProductName,
		"app_name":               s.runtimeFacts.AppName,
		"app_version":            s.runtimeFacts.AppVersion,
		"deployment_environment": s.runtimeFacts.Environment,
		"public_url":             s.runtimeFacts.PublicURL,
	}
}

func runtimeFactsTimezone(metadata domain.JSONMap, fallback string) (string, *time.Location) {
	candidates := []string{
		strings.TrimSpace(anyString(metadata["user_timezone"])),
		strings.TrimSpace(anyString(metadata["timezone"])),
		strings.TrimSpace(fallback),
	}
	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}
		location, err := time.LoadLocation(candidate)
		if err == nil {
			return candidate, location
		}
	}
	return "UTC", time.UTC
}
