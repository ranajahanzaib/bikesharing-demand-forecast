# Local API

`make dev` runs the Go standard-library server on `127.0.0.1:8080`. The server refuses non-loopback bind addresses, serves the local workbench and public project docs, and reads results from `data/results/`. It is for local development only; it has no user authentication and must not be exposed to a network.

## Endpoints

### `GET /api/health`

Returns `{"status":"ok","scope":"local-only"}`. This confirms that the HTTP process responds; it does not mean data is fresh or model quality is acceptable.

### `GET /api/artifacts`

Returns an `artifacts` array for regular `.json` files within the 10 MiB limit whose top-level schema version is supported and whose forecast/evaluation list is nonempty. Unsupported files and symlinks are skipped. Each row includes filename, kind, model, schema version, creation time, and size.

### `GET /api/artifacts/{filename}`

Returns a validated result artifact. The filename must be a basename ending in `.json`; directory traversal and symlinks are rejected. Missing files return 404, unsupported/oversized result files return 422, and malformed names return 400. Responses are marked `no-store`.

The API does not accept uploads, execute jobs, access raw trip data, store secrets, or create/modify model-registry state. Browser file imports remain available in the static viewer.
