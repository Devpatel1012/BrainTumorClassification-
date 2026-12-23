# BrainScan AI frontend

A Next.js interface for the Flask classifier in the parent folder.

## Run it locally

You need Node.js 20.9 or newer, and the Flask server running on port 5000.

```bash
# Terminal 1, from the repository root
python app.py

# Terminal 2
cd frontend
npm install
npm run dev
```

Open http://localhost:3000.

## How it connects

The browser only talks to Next.js, which forwards two paths to Flask (see `next.config.ts`):

- `/api/predict` goes to `POST /predict`
- `/static/*` serves the uploaded scan

If Flask runs somewhere else, set its address before `npm run build` or `npm run dev`:

```bash
BACKEND_URL=https://your-flask-app.example.com npm run build
```

## Scripts

- `npm run dev` starts the development server
- `npm run build` makes a production build, and `npm run start` serves it
- `npm run lint` runs ESLint
