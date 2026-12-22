# Build MinIO from its official source code
FROM golang:1.24.8-bookworm AS builder

# Use a specific MinIO release for reproducibility
RUN CGO_ENABLED=0 go install -v github.com/minio/minio@RELEASE.2025-10-15T17-29-55Z

# Create a lightweight environment to run MinIO
FROM debian:bookworm-slim

# Install certificates and curl for health checks
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# Copy the compiled MinIO executable
COPY --from=builder /go/bin/minio /usr/local/bin/minio

# Expose the API and console ports
EXPOSE 9000 9001

ENTRYPOINT ["minio"]