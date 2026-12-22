# ScamShield AI — Windows setup

1. Download the ZIP to your Windows laptop or desktop, then right-click and select **Extract All**. Open the extracted `scamshield-ai` folder.
2. Double-click **Setup_Windows.cmd** (do not launch directly inside the compressed ZIP).
3. Allow Windows Package Manager to install Python 3.12 and Git if prompted. It may require you to confirm install agreements or approve an installer. No passwords, API keys or paid services are required.
4. The launcher creates a project-local `.venv`, installs the Python dependencies, runs `pip check`, trains the actual model and executes the test suite.
5. If every application check succeeds, ScamShield AI starts at http://127.0.0.1:8501. If the browser does not open automatically, paste this address into Edge or Chrome.
6. Keep the terminal window open while using the app. Press Ctrl+C or close the terminal to stop the app.
7. For future use, double-click **Run_ScamShield.cmd**.

## Troubleshooting

- An internet connection is needed for the first installation. Allow the official installer prompts yourself.
- If `winget` is unavailable, install/update **App Installer** from the Microsoft Store, or manually install Python 3.12 from https://www.python.org/downloads/ and Git from https://git-scm.com/download/win. Then rerun setup.
- If a Git installer fails, the local app can still run; resolve Git before repository upload.
- If port 8501 is already in use, close the other Streamlit instance and rerun, or start with `.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.address 127.0.0.1`.
- If setup stops, do not ignore the error. Share a screenshot or copy the error (redact secrets).
- Local data is stored in `runtime/research.sqlite`. Do not upload this file to GitHub.
- The PowerShell script is run under a process-only execution-policy override; it does not change machine-wide policy. It never disables antivirus or firewall.
- The Windows installer was prepared in a Linux environment. The application is tested there, but the Windows launcher itself cannot be executed on that environment and device-specific installation is not yet verified.
