# ARQON AI Frontend

React, TypeScript, and Vite application for the ARQON AI workspace.

## Local development

Use Node.js 20.19+ (Node.js 24 was used for validation).

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

By default, the frontend calls `/api/v1` through the Vite development proxy at `http://127.0.0.1:8000`. Set `VITE_DEV_API_PROXY_TARGET` when the backend runs elsewhere. For deployment, configure a same-origin reverse proxy for `/api/v1`, or provide an appropriate `VITE_API_BASE_URL`.

## Validation

```powershell
npm run build
npm run lint
npm test
```

Dataset upload/profile, monitoring, health, and AEI recommendations use existing backend routes. Experiment history browsing, model registry, and explainability are marked unavailable because the backend has no corresponding public API routes.
