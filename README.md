# AiNationalCard

AiNationalCard is an API-based Iranian National ID Card detection and OCR service designed for local and LAN deployment.

The service receives an image, detects the National ID Card, rectifies its perspective, extracts identity fields, validates the results, and returns a structured response suitable for integration with internal applications and services.

## Features

- Iranian National ID Card detection
- Automatic card localization and perspective correction
- Automatic field extraction
- Persian OCR with multiple recognition paths
- National ID checksum validation
- Field confidence and review status
- Concurrent API request processing
- Unique tracking ID for each request
- Health and readiness endpoints
- Offline-capable runtime after installation
- LAN deployment support
- Structured JSON responses

## Extracted Fields

The service currently focuses on the following fields:

- National ID
- First Name
- Last Name
- Father's Name
- Date of Birth
- Expiry Date

Fields that cannot be read with sufficient confidence are returned for review instead of being silently guessed.

## Architecture

```text
Input Image
    |
    v
Card Detection
    |
    v
Card Verification
    |
    v
Perspective Rectification
    |
    v
Field Localization
    |
    v
OCR Engines
    |
    v
Consensus & Validation
    |
    v
Structured API Response
```

The OCR pipeline keeps literal recognition evidence and uses validation and agreement between recognition paths to reduce incorrect automatic acceptance.

National ID checksum validation is used as a validation signal and is not used to invent or repair digits.

## API

Default local address:

```text
http://127.0.0.1:8510
```

For LAN deployment, the service can listen on:

```text
0.0.0.0:8510
```

### Health Check

```http
GET /health
```

Returns service and OCR engine status.

### Readiness Check

```http
GET /ready
```

Indicates whether the service is ready to accept OCR requests.

### Extract National ID Card

```http
POST /v1/extract
```

The request accepts an image file using `multipart/form-data`.

Example with Python:

```python
import requests

url = "http://127.0.0.1:8510/v1/extract"

headers = {
    "X-API-Key": "YOUR_API_KEY"
}

with open("card.jpg", "rb") as image:
    response = requests.post(
        url,
        headers=headers,
        files={"file": image},
        timeout=120,
    )

print(response.json())
```

## Concurrency

`POST /v1/extract` accepts one multipart field, `file`. It uses automatic card
detection and the default OCR acceptance policy.

Each Uvicorn process runs up to two independent OCR subprocesses by default.
Each subprocess loads its models on first use and reuses them across requests.
Run one Uvicorn process initially to share admission control across requests.
Set `OCR_CONCURRENCY` to tune capacity for the target CPU and memory. The total
OCR capacity is the Uvicorn process count multiplied by `OCR_CONCURRENCY`.

When an OCR slot is unavailable for 10 seconds, the API returns HTTP 503
with a `Retry-After` header. The 10 seconds apply to slot acquisition.

For a local preview, run `RUN_SWAGGER.bat` and open
`http://127.0.0.1:8511/docs`. In two browser tabs, submit two images close
together. In Swagger's response headers, `X-OCR-Active-At-Start: 2` shows
that another extraction was in progress when that request started.
`X-OCR-Queue-Wait-Ms` reports the time spent acquiring an OCR slot.

## Request Tracking

Each request can be associated with a unique tracking identifier.

The tracking ID can be used to correlate API responses with server-side operational logs without storing sensitive card information in normal request logs.

Example response header:

```text
X-Track-ID: <unique-request-id>
```

## Review Handling

OCR is not treated as infallible.

When available evidence is insufficient or recognition engines disagree, the response can indicate that manual review is required.

Typical cases include:

- OCR engine disagreement
- Low-quality field image
- Missing field reading
- Invalid National ID checksum
- Invalid or incomplete date
- Insufficient recognition confidence

Consumers should use the structured review state instead of assuming every returned OCR string is verified.

## Security

Do not commit secrets or personal identity data to the repository.

The following files and data must remain outside Git:

```text
.env
API keys
real National ID Card images
OCR result files containing personal data
runtime logs containing sensitive values
temporary output files
```

Use `.env.example` only for documenting required environment variables.

## Repository Structure

```text
AiNationalCard/
├── service_api.py
├── company_api.py
├── cardreader_module.py
├── detector.py
├── card_verifier.py
├── pipeline.py
├── local_worker.py
├── ocr_process.py
├── ocr_server.py
├── ocr_ensemble.py
├── persian_reader.py
├── names_reader.py
├── regions.py
├── validation.py
├── presentation.py
├── quality.py
├── quality_recovery.py
│
├── models/
├── templates/
├── tests/
├── tools/
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── RUN_COMPANY_SERVICE.bat
```

Development artifacts, temporary repair scripts, generated reports, test outputs, real card images, virtual environments, and runtime caches should not be committed to the repository.

## Running the Service

From the project directory:

```powershell
cd "C:\path\to\AiNationalCard"
```

Start the API:

```powershell
.\RUN_API.bat
```

To change the OCR capacity before startup:

```powershell
$env:OCR_CONCURRENCY="2"
.\RUN_API.bat
```

Open the API documentation:

```text
http://127.0.0.1:8510/docs
```

Check service health:

```text
http://127.0.0.1:8510/health
```

## Production Notes

Before deployment:

- Keep API credentials outside Git
- Use an appropriate worker count for the target hardware
- Restrict network access to trusted systems
- Configure the required Windows firewall rule for LAN access
- Run regression tests after OCR-related changes
- Keep the validated OCR core unchanged unless a specific regression has been reproduced
- Monitor request latency and service errors under concurrent load

## Project Principle

AiNationalCard follows a conservative identity-processing principle:

> Prefer an explicit review state over silently returning an unsupported identity value.

The service is designed to preserve OCR evidence, validate structured fields, and keep uncertainty visible to downstream systems.