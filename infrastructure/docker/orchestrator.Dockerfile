FROM golang:1.23-alpine AS builder
WORKDIR /src
COPY go.mod go.sum* ./
RUN go mod download || true
COPY services/orchestrator services/orchestrator
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /bin/orchestrator ./services/orchestrator

FROM alpine:3.20
RUN apk add --no-cache ca-certificates
WORKDIR /app
COPY --from=builder /bin/orchestrator /bin/orchestrator
ENTRYPOINT ["/bin/orchestrator"]
