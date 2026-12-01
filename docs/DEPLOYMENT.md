# GridSense AI — Public Cloud Deployment Guide

GridSense AI ships with a **single-container Docker setup** (`Dockerfile` + `scripts/start_production.py`) and a **Render Blueprint** (`render.yaml`) so you can publish a live public `https://` URL that anyone in the world can open.

---

## Path A: Deploy on Render (Free Public URL + PostgreSQL)

1. **Push Project to GitHub**
   ```powershell
   cd C:\Users\dhruv\.gemini\antigravity\scratch\gridsense-ai
   git init
   git add .
   git commit -m "Initial GridSense AI deployment"
   ```
   Create a new repository on GitHub, then push (`git remote add origin ...` and `git push -u origin main`).
   *(Note: `.gitignore` automatically excludes `.venv/`, local `.db` files, and secrets.)*

2. **Deploy Blueprint on Render**
   - Sign up / sign in at `https://render.com` with your GitHub account.
   - Click **New + → Blueprint**.
   - Select your `gridsense-ai` GitHub repository.
   - Render automatically reads `render.yaml`, creates the `gridsense-ai` Docker web service and `gridsense-db` PostgreSQL database, generates `GRIDSENSE_AUTH_SECRET_KEY`, and deploys your public `https://...onrender.com` URL.

---

## Path B: Deploy on Hugging Face Spaces (Free 16 GB RAM Docker)

1. Go to `https://huggingface.co/new-space`.
2. Enter a Space name (e.g. `gridsense-ai`), select **Docker** as the Space SDK (**Blank** template), and set visibility to **Public**.
3. Push this repository (excluding `.venv/` and `data/*.db`) to your Space's Git URL, or upload the files via the Space's **Files** tab.
4. Add Space Secrets in **Settings → Variables and secrets**:
   - `GRIDSENSE_AUTH_SECRET_KEY` = any long random string
   - `GRIDSENSE_AUTH_ENABLED` = `true`
5. Hugging Face builds `Dockerfile` automatically and starts `scripts/start_production.py` on port `7860`, giving you a live public URL (`https://huggingface.co/spaces/<your-user>/gridsense-ai`).

---

## Post-Deploy Security Checklist
1. Open your public URL and sign in as `admin` (`GridSense@2026`).
2. Go to **11 · Access & Users** and change or disable the starter demo passwords, or provision personal accounts for your team.
