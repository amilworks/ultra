.PHONY: test lint integration soak run migrate scan-uploads tidy generate generate-check

# sqlc needs a newer Go than the control plane: with "auto", go fetches it.
SQLC := GOTOOLCHAIN=auto go run github.com/sqlc-dev/sqlc/cmd/sqlc@v1.31.1

generate:
	$(SQLC) generate

# Shows what differs, and fails, when the generated queries do not match their sources.
generate-check:
	$(SQLC) diff

# -count=1: some tests read files outside this module, and the test cache does not see those change.
test:
	go test -count=1 ./...

lint:
	go vet ./...
	@files="$$(gofmt -l .)"; [ -z "$$files" ] || { echo "Not formatted, run gofmt -w on:"; echo "$$files"; exit 1; }

# All tests, with both servers. -p=1: the packages share one database.
integration: export ULTRA_CONTROL_TEST_DATABASE_URL ?= postgresql://postgres:postgres@127.0.0.1:55432/bisque_ultra_test
integration: export ULTRA_CONTROL_TEST_NATS_URL ?= nats://127.0.0.1:4222
integration: export ULTRA_CONTROL_TEST_REQUIRE_SERVICES = 1
integration:
	ULTRA_CONTROL_DATABASE_URL="$$ULTRA_CONTROL_TEST_DATABASE_URL" go run ./cmd/ultra-control migrate
	go test -count=1 -p=1 ./...

soak:
	go test ./internal/runcontrol -run 'TestServiceControlPlaneSoakConcurrentIdempotentRunsAndWorkerEvents|TestServiceControlPlaneSoakHighVolumeToolEventsRemainReplayable' -count=1

run:
	go run ./cmd/ultra-control

migrate:
	go run ./cmd/ultra-control migrate

scan-uploads:
	go run ./cmd/ultra-control scan-uploads

tidy:
	go mod tidy
