# Neural Palp — 24x7 Cloud Deploy + Laptop Sync Guide (Option B)

Follow these 4 steps to deploy **Neural Palp** free on **Hugging Face Spaces** (16 GB RAM, always-on HTTPS) while syncing all user data directly back to your laptop (`d:\Capstone\user_sessions\`).

---

## Step 1: Create a Free Hugging Face Space
1. Go to **https://huggingface.co/spaces** → click **New Space**.
2. Name it `neural-palp` (or anything you like).
3. Select **SDK → Docker** → **Blank** → **CPU Basic (Free, 16 GB RAM)**.
4. Click **Create Space**.

---

## Step 2: Upload Only the Required Inference Files
Upload (via web UI or `git push`) **only these files** into your Space *(do NOT upload large training datasets or `serviceAccountKey.json`)*:
- `Dockerfile`
- `requirements_deploy.txt`
- `app.py`
- `config.py`
- `models/` (the whole folder)
- `templates/index.html`
- `checkpoints/fusion_best.pth` *(the only checkpoint the app needs — it already contains the physio + facial models)*

> **Checkpoints are not in the GitHub repo** (they are gitignored). If you build from a fresh clone, either copy your local `checkpoints/fusion_best.pth` into the `checkpoints/` folder before building, **or** upload it somewhere with a direct download link (e.g. a GitHub Release asset) and add a Space **variable** `FUSION_CHECKPOINT_URL` with that link — the app downloads it on startup. Without either, the app stops with a clear "Model checkpoint not found" message.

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
