# Push this repo to a new public GitHub repository

The project is already committed locally. Create the repo on GitHub and push:

## Option A: Using GitHub website

1. **Create a new repository on GitHub**
   - Go to [https://github.com/new](https://github.com/new)
   - Repository name: `tda-satellite-demo` (or any name you prefer)
   - Description: *TDA for satellite imagery — interactive Jupyter demo (Ver Hoef et al.)*
   - Choose **Public**
   - Do **not** initialize with a README, .gitignore, or license (we already have these)

2. **Add the remote and push** (in this project folder):

   ```bash
   git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/tda-satellite-demo.git
   git branch -M main
   git push -u origin main
   ```

   Replace `<YOUR_GITHUB_USERNAME>` with your GitHub username.

## Option B: Using GitHub CLI (if you install it later)

```bash
gh repo create tda-satellite-demo --public --source=. --remote=origin --push
```

---

After pushing, update the clone URL in **README.md** (replace `YOUR_USERNAME` with your actual GitHub username) so the "Clone the repo" instructions are correct.
