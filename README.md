# 🌊🍃🚀 Marimo + GitLab Pages Template

Welcome! This repository is a **template for deploying [Marimo](https://github.com/marimo-team/marimo)** notebooks to the web using **GitLab CI/CD and GitLab Pages**.

With just a few steps, you’ll have interactive notebooks hosted online — perfect for tutorials, documentation, or showcasing your work.

---

## 🧰 How It Works

This template automates the process of converting Marimo Python notebooks (`.py`) into static HTML using `marimo export html-wasm`, and then deploys them to **GitLab Pages**.

---

## 📝 Steps to Use

1. **🍴 Fork this repository**  
   Create your own copy by clicking “Fork” at the top right of this page.

2. **📂 Add your notebooks**  
   Put your Marimo notebooks in the `notebooks/` directory.  
   Example: `notebooks/my_notebook.py`

3. **🔧 Configure GitLab Pages access**  
   - Go to **Settings → Pages**
   - Ensure visibility is set to **public** (if you want to share your notebooks openly)
   - That’s it — GitLab will handle the deployment

---

## 🌐 Accessing Your Notebooks

Once deployed, your notebooks will be available at:
`https://ausbildung.pages.fhnw.ch/<your-repo-name>`

The deployment script creates an index file, including links to all notebooks

### 🔍 Example:
- **This template:**  
  👉 [ausbildung.pages.fhnw.ch/marimo-gitlab-template](https://ausbildung.pages.fhnw.ch/marimo-gitlab-template)




---

## ⚙️ What Happens Behind the Scenes

- GitLab CI/CD installs Marimo
- It runs `marimo export html-wasm` on each notebook
- Output HTML files go into the `public/` directory (required by GitLab Pages)
- GitLab Pages deploys everything in `public/`

---

## 💬 Need Help?

Feel free to contact [Tilman Schieber](tilman.schieber@fhnw.ch) or open an issue in this repository.

---

## 📚 Learn More

- [Marimo Documentation](https://github.com/marimo-team/marimo)
- [GitLab Pages Guide](https://docs.gitlab.com/ee/user/project/pages/)
- [GitLab CI/CD Basics](https://docs.gitlab.com/ee/ci/)

---

Happy publishing! 🎉
