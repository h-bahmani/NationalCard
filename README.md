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

Each Uvicorn process starts OCR subprocesses on demand and retains up to two
idle subprocesses with loaded models. OCR uses the bundled CPU models. The
application has no fixed OCR admission limit. Available CPU, memory, and
server concurrency settings determine throughput under load.

For a local preview, run `RUN_API.bat 8511` and open
`http://127.0.0.1:8511/docs`. Swagger shows the total request duration after
you execute a request.

## CPU OCR evaluation

The field cascade starts with the bundled light recognizers. Bina remains
available for fields with insufficient evidence. When its first two readings
are identical and high-confidence and an independent recognizer agrees, the
third Bina view is skipped. The existing acceptance and review checks still run.

### Recognizer comparison

The same 18 original field crops from three real cards were tested on the
local Windows CPU. Labels were checked visually against the images. Text was
compared after the existing field normalization and removal of whitespace.
The figures are measurements for one crop per field and one model at a time.
RSS increase includes the runtime libraries loaded by each isolated process.

| Recognizer | Weight file (MB) | Median per crop (ms) | Observed RSS increase (MiB) | Exact crops |
| --- | ---: | ---: | ---: | ---: |
| Persian CRNN | 18.6 | 30.6 | 130 | 17/18 |
| PP-OCRv5 Arabic Mobile | 7.9 | 33.1 | 255 | 10/18 |
| Bina | 62.1 | 566.6 | 243 | 9/18 |
| Arabic PP-OCRv6 Small | 12.4 | 35.7 | 243 | 8/18 |

The [Persian CRNN](https://huggingface.co/hezarai/crnn-base-fa-v2),
[PP-OCRv5 Mobile](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec),
bundled Bina license, and
[Arabic PP-OCRv6 Small model card](https://huggingface.co/medyas/arabic_PP-OCRv6_small_rec)
declare Apache-2.0. PP-OCRv6 Small ran on the existing Paddle runtime and was
evaluated at revision `0f1155db29389258f18e9232a770859719d3c6e9`.
It missed one father's name read by Bina and did not replace any model.
The [Persian Pixel paper](https://arxiv.org/abs/2607.20385) describes synthetic
Persian training data, and
[CardNumber-DeepOCR](https://github.com/ali-sedaghi/CardNumber-DeepOCR) shows a
card-number training pipeline. Both are training references. Deployment
accuracy must be measured on held-out, manually labeled cards.

### API comparison with baseline `5f1d066`

An isolated local Uvicorn instance ran each version on the same CPU. The two
versions returned identical JSON for the three labeled cards and matched all
18 field labels in both modes. No images or labels are included in the repository.

| Load | Baseline | Candidate |
| --- | ---: | ---: |
| One request, card 1 | 7.14 s | 6.21 s |
| One request, card 2 | 10.75 s | 7.70 s |
| One request, card 3 | 12.10 s | 9.89 s |
| Three distinct requests, last response | 19.66 s | 16.70 s |
| Three distinct requests, successful responses | 3/3 | 3/3 |
| Three distinct requests, aggregate process RSS | 1919 MiB | 1984 MiB |
| Three distinct requests, aggregate CPU time | 126.70 s | 109.23 s |
| Five distinct requests, last response | 41.95 s | 34.89 s |
| Five distinct requests, successful responses | 5/5 | 5/5 |
| Five distinct requests, aggregate process RSS | 3013 MiB | 3014 MiB |
| Five distinct requests, aggregate CPU time | 253.38 s | 233.81 s |

Peak aggregate RSS sums the API and its child processes and can count shared
pages more than once. CPU and latency figures describe one wave per level on
this machine. All five responses matched between versions in the five-request
wave. The ten-request wave was skipped on both versions because available
system memory fell below the evaluation's starting threshold. These results
verify sample parity. A production accuracy claim requires a larger labeled
set. Concurrent response times below 10 seconds were not achieved.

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
