# Neural Palp — Deploy Guide

> **Note (2026):** Hugging Face now requires a paid **PRO** plan ($9/month) to create Docker Spaces; free accounts can only create *Static* Spaces, which cannot run this Flask + PyTorch app. So there are two ways to put Neural Palp online:
> - **Option A — Free:** run it on your laptop and share it through a Cloudflare HTTPS tunnel (below). Works only while the laptop is on.
> - **Option B — 24x7:** Hugging Face Space with a PRO account (Steps 1–4 further down).

---

## Option A: Free Public Link from Your Laptop (Cloudflare Tunnel)
1. Get the latest code: in `d:\Capstone` run `git pull` (or download the ZIP from GitHub).
2. Install Cloudflare's tunnel tool once: `winget install Cloudflare.cloudflared`
3. Double-click **`START_PUBLIC_SERVER.bat`**. It:
   - installs/repairs the Python packages from `requirements.txt` if needed,
   - starts the server (`python app.py`) in a new window — on first run it downloads the model file `checkpoints/fusion_best.pth` (~50 MB) from the GitHub Release if it is not there yet,
   - prints a public link like `https://xxxx.trycloudflare.com`.
4. Share that link. Keep **both windows open** while people use it. All sessions are saved on the laptop in `user_sessions\`.

The link changes every time you restart the script.

---

## Option B: 24x7 on Hugging Face Spaces (needs PRO)

Follow these 4 steps to deploy **Neural Palp** on **Hugging Face Spaces** (16 GB RAM, always-on HTTPS) while syncing all user data directly back to your laptop (`d:\Capstone\user_sessions\`).

---

## Step 1: Create a Hugging Face Space
1. Go to **https://huggingface.co/spaces** → click **New Space**.
2. Name it `neural-palp` (or anything you like).
3. Select **SDK → Docker** (needs PRO) → **Blank** → **CPU Basic (16 GB RAM)**.
4. Click **Create Space**.

---

## Step 2: Upload Only the Required Inference Files
Upload (via **Files → Add file → Upload files** in the web UI) **only these files** into your Space, keeping the folder structure *(do NOT upload training datasets, `serviceAccountKey.json`, or replace the Space's own `README.md`)*:
- `Dockerfile`
- `.dockerignore`
- `requirements_deploy.txt`
- `app.py`
- `config.py`
- `models/` (the whole folder)
- `templates/index.html`

Take them from the latest `main` branch on GitHub (or run `git pull` on your laptop first), so you get the current fixes.

> **The model file is downloaded automatically.** `app.py` needs only `checkpoints/fusion_best.pth` (it already contains the physio + facial models). It is published as a GitHub Release asset (`v1.0`), and the Dockerfile's `FUSION_CHECKPOINT_URL` points to it, so the app downloads it on first start — you do **not** need to upload it. To use a different model file, add a Space **variable** `FUSION_CHECKPOINT_URL` with its direct download link, or put the file at `checkpoints/fusion_best.pth` before building.

---

## Step 3: Add Firebase Secret (Keeps Key Private)
1. In your Hugging Face Space → **Settings → Variables and secrets → New secret**.
2. Name: `FIREBASE_SERVICE_ACCOUNT_JSON`
3. Value: Open `d:\Capstone\serviceAccountKey.json` in Notepad, copy the **entire JSON text**, and paste it as the secret value.
4. Click **Save** — the Space will rebuild and give you a live HTTPS URL like:  
   `https://<your-username>-neural-palp.hf.space`

*(Because Hugging Face Spaces runs over HTTPS, anyone opening the link on their phone or laptop automatically uses their browser's camera via `getUserMedia` + live Firebase wearable!)*

---

## Step 4: Sync All User Data Back to Your Laptop
Whenever anyone completes a stress test on the deployed website, their session and telemetry CSV are saved both on the Space and in Firebase (`/user_sessions`).

To pull everything onto your laptop (`d:\Capstone\user_sessions\`):

```cmd
# Option 1: Sync directly from Firebase
python sync_from_cloud.py

# Option 2: Sync directly from your deployed website URL
python sync_from_cloud.py --url https://<your-username>-neural-palp.hf.space
```
