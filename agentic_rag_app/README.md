# WeKnowTH Employee Handbook Portal

A role-based handbook portal built on FastAPI. Administrators upload PDFs, generate embeddings, and inspect index metadata; employees ask questions and receive answers grounded in retrieved handbook pages.

## Project structure

```text
weknowth_rag_proj/
├── main.py                         # FastAPI application and CLI entry point
├── requirements.txt                # Python dependencies
├── .env                            # Local provider selection and API key configuration
├── templates/
│   └── index.html                  # Dedicated HTML/CSS/JavaScript portal
├── src/
│   ├── config/settings.py          # Provider, model, path, and chunk settings
│   ├── constants/rag.py            # Grounded-answer instructions
│   ├── controller/
│   │   ├── routes.py               # Portal, authentication, admin, and chat endpoints
│   │   └── schemas.py              # Request and response models
│   ├── data/
│   │   ├── pdf_loader.py           # PDF text extraction
│   │   └── text_chunker.py         # Page-aware overlapping chunks
│   ├── factory/
│   │   ├── chroma_factory.py       # Persistent Chroma collection
│   │   ├── openai_client_factory.py
│   │   ├── model_provider.py       # Shared provider interface
│   │   ├── openai_provider.py     # OpenAI embeddings and answer generation
│   │   ├── gemini_provider.py     # Gemini embeddings and answer generation
│   │   └── provider_factory.py    # Select provider from RAG_PROVIDER
│   ├── models/rag_service.py       # Indexing, retrieval, and answer generation
│   ├── exceptions/rag_exceptions.py
│   └── utils/logging.py
├── datasets/
│   ├── raw/                        # Optional source PDFs for CLI indexing
│   ├── processed/                  # Admin-uploaded PDFs awaiting/after indexing
│   ├── app/
│   └── stagging/                   # Existing directory name
├── artifacts/chroma_db/            # Persistent vector database (generated)
├── logs/                            # Application logs
└── docs/architecture.md            # High-level RAG flow
```

## Setup and run

1. Create/activate the virtual environment and install the dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Set the provider and its API key in `.env`. The provider defaults to OpenAI:

   ```env
   RAG_PROVIDER=openai
   OPENAI_API_KEY=your_openai_api_key
   # Or choose Gemini:
   # RAG_PROVIDER=gemini
   # GEMINI_API_KEY=your_gemini_api_key
   ```

   Optional model overrides are `OPENAI_EMBEDDING_MODEL`, `OPENAI_GENERATION_MODEL`,
   `GEMINI_EMBEDDING_MODEL`, and `GEMINI_GENERATION_MODEL`. The legacy `EMBEDDING_MODEL`
   and `GENERATION_MODEL` settings remain supported as OpenAI-only overrides.
3. Start the API and portal:

   ```powershell
   python main.py
   ```

4. Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

The portal is the standalone [`templates/index.html`](templates/index.html) file, served at `/` by FastAPI. No separate frontend server or build step is required.

> **Open the portal at `/`, not `/docs`.** The root URL displays the Admin/Employee sign-in page. `/docs` is FastAPI's developer API explorer, so it displays API endpoints rather than the portal UI. The API powers sign-in, handbook uploads and metadata, and RAG chat behind the portal.

## Roles and portal workflow

| Role | Demo username / password | Portal capabilities |
|---|---|---|
| Admin | `admin` / `admin` | Upload PDFs, perform embedding, view index and file metadata, and ask handbook questions |
| Employee | `vinoth` / `vinoth` | Ask handbook questions and view answers with source page references |

These fixed credentials are for local demonstration only. Replace them with a proper identity provider and secret-backed user management before deployment.

1. Sign in through the portal. The UI calls `GET /auth/me`; the API validates the supplied HTTP Basic credentials and returns the role.
2. As admin, select the provider and answer model from **AI model**. The change applies to all users until the server restarts; the provider configured in `.env` is used again on the next start.
3. Upload a PDF. The API stores it under `datasets/processed/` and rejects duplicate file names.
4. Select the uploaded PDF and click **Perform embedding**. The service extracts pages, chunks the text, obtains embeddings from the selected provider, and writes vectors and metadata to that provider's persistent ChromaDB collection.
5. Review vector totals, indexed handbook/page counts, model/chunk settings, and each processed PDF's status in the admin inventory.
6. Either role can ask a question. The service embeds the question with the selected provider, retrieves relevant handbook chunks, asks that provider's generation model for an answer grounded only in those chunks, and returns source pages.

OpenAI uses the `employee_handbook` collection by default; Gemini uses a separate
`employee_handbook_gemini` collection because providers can produce vectors with different
dimensions. The admin selector is available only for providers with an API key configured. After
switching providers, re-index PDFs in the selected provider's collection before asking questions
if it does not already contain vectors. The admin dashboard displays the active provider and model
names.

## API reference

All protected routes use HTTP Basic authentication. The admin role is required for upload, indexing, metadata, and health; both roles can ask questions.

| Method | Path | Access | Purpose |
|---|---|---|---|
| `GET` | `/` | Public | Serve the HTML portal |
| `GET` | `/auth/me` | Both roles | Validate credentials and return the current role |
| `GET` | `/health` | Admin | Return API status and indexed vector count |
| `POST` | `/admin/provider` | Admin | Select `{"provider":"openai"}` or `{"provider":"gemini"}` for this server process |
| `POST` | `/documents/upload` | Admin | Accept multipart field `file` and save the PDF to `datasets/processed/` |
| `POST` | `/documents/index` | Admin | Index `{"file_name":"handbook.pdf"}` into ChromaDB |
| `GET` | `/admin/metadata` | Admin | Return model, collection, vector, and per-PDF metadata |
| `POST` | `/ask` | Both roles | Accept `{"question":"How many casual leaves are allowed?","top_k":3}` and return an answer with sources |

Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Errors from document indexing and question answering retain their human-readable `detail` and
include a stable `X-Error-Code` response header, such as `DOCUMENT_NOT_FOUND` or `RETRIEVAL`.
Application logs are written to `logs/application.log`; the file rotates at 2 MB and keeps three
backups.

## Sequence flow

The diagram shows sign-in and the two main role paths. Uploading and embedding is an admin-only workflow; employee access is limited to the question-answer flow.

<!-- mermaid-checked: every participant uses `participant Id as "Label"`, no \n in aliases/messages/notes, every alt/opt/loop closed by end, no `:` inside any alias -->
```mermaid
sequenceDiagram
    participant User as "Admin or Employee"
    participant Browser as "HTML Portal"
    participant API as "FastAPI API"
    participant Auth as "Role Check"
    participant Files as "Processed PDFs"
    participant PDF as "PDF Loader and Chunker"
    participant Embeddings as "OpenAI or Gemini Embeddings"
    participant Chroma as "Chroma Vector Database"
    participant AnswerModel as "OpenAI or Gemini Answer Model"

    User->>Browser: Open portal
    Browser->>API: GET /
    API-->>Browser: Return templates/index.html
    User->>Browser: Submit username and password
    Browser->>API: GET /auth/me with Basic credentials
    API->>Auth: Validate credentials and resolve role
    Auth-->>API: Admin or employee role
    API-->>Browser: Return authenticated role

    alt Admin workflow
        Browser->>API: GET /admin/metadata
        API->>Auth: Require admin role
        Auth-->>API: Admin authorized
        API->>Chroma: Read vector count and document metadata
        Chroma-->>API: Return indexed metadata
        API-->>Browser: Return admin dashboard data
        User->>Browser: Choose PDF and upload
        Browser->>API: POST /documents/upload
        API->>Auth: Require admin role
        Auth-->>API: Admin authorized
        API->>Files: Save PDF in datasets/processed
        Files-->>API: Confirm saved file
        API-->>Browser: Return file name and size
        User->>Browser: Select PDF and perform embedding
        Browser->>API: POST /documents/index
        API->>Auth: Require admin role
        Auth-->>API: Admin authorized
        API->>PDF: Extract pages and create text chunks
        PDF-->>API: Return page-aware chunks
        API->>Embeddings: Embed document chunks with configured provider
        Embeddings-->>API: Return chunk vectors
        API->>Chroma: Store vectors and source metadata
        Chroma-->>API: Confirm indexed chunks
        API-->>Browser: Return page and chunk totals
        Browser->>API: GET /admin/metadata
        API->>Chroma: Read refreshed index metadata
        Chroma-->>API: Return vector and document metadata
        API-->>Browser: Refresh dashboard and inventory
    else Employee workflow
        User->>Browser: Ask handbook question
    end

    opt Either role asks a question
        Browser->>API: POST /ask
        API->>Auth: Validate role
        Auth-->>API: Request authorized
        API->>Embeddings: Embed question
        Embeddings-->>API: Return question vector
        API->>Chroma: Retrieve relevant chunks and source pages
        Chroma-->>API: Return handbook context
        API->>AnswerModel: Generate grounded answer with configured provider
        AnswerModel-->>API: Return grounded answer
        API-->>Browser: Return answer and source references
        Browser-->>User: Display answer and handbook pages
    end
```

## Development guidelines

- **Keep layers focused:** routes handle HTTP, schemas define API contracts, `RAGService` coordinates retrieval/indexing, and data/factory modules handle PDF, embedding clients, and Chroma setup.
- **Keep the frontend dedicated:** make portal layout and browser behavior changes in `templates/index.html`; keep API authentication and authorization enforced in FastAPI, not only in JavaScript.
- **Preserve role boundaries:** only admins may upload, index, view admin metadata, or access health; both roles may use `/ask`. Add authorization dependencies to any new protected endpoint.
- **Keep uploads staged:** portal uploads belong in `datasets/processed/`. Do not index the file until the admin explicitly starts embedding. Never overwrite an existing upload silently.
- **Ground answers and retain citations:** answer generation should use retrieved handbook context only. Preserve source file and page metadata through retrieval and into the response.
- **Keep configuration out of code:** set the selected provider's API key in `.env`; configure model names and chunk sizes through `src/config/settings.py` and environment overrides. Never commit credentials.
- **Surface failures:** return explicit HTTP errors for invalid credentials, forbidden roles, invalid/missing PDFs, duplicate uploads, and provider/RAG errors. The portal should show API failures rather than imply success.
- **Validate changes:** run `python -m compileall -q main.py src`, test relevant API role/flow behavior, and verify the portal at `/`. For UI changes, test both admin and employee views.

## CLI

The API entry point also supports direct indexing and questions:

```powershell
python main.py index datasets/processed/WEKNOWTH_Employee_Handbook.pdf
python main.py ask "How many casual leaves are allowed?"
```
