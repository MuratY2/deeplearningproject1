# Bootstrap: identical first code cell of every notebook (source: notebooks/bootstrap.py).
# Needs two secrets on Colab (key icon -> Secrets, notebook access on) or on
# Kaggle (Add-ons -> Secrets, attached to the notebook; Internet on):
#   HF_TOKEN      Hugging Face token with write access
#   GITHUB_TOKEN  fine-grained GitHub token, only MuratY2/deeplearningproject1, Contents: read-only
import base64
import os
import subprocess
import sys

REPO_URL = "https://github.com/MuratY2/deeplearningproject1.git"

if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    from kaggle_secrets import UserSecretsClient
    PLATFORM, REPO_DIR = "kaggle", "/tmp/dlproject"  # outside /kaggle/working, so not saved as output
    _get_secret = UserSecretsClient().get_secret
else:
    from google.colab import userdata
    PLATFORM, REPO_DIR = "colab", "/content/dlproject"
    _get_secret = userdata.get

os.environ["HF_TOKEN"] = _get_secret("HF_TOKEN")
# git reads the GitHub token from environment variables only: it is not written
# to disk and never appears in a URL, a command line or an error message.
_basic = base64.b64encode(("x-access-token:" + _get_secret("GITHUB_TOKEN")).encode()).decode()
os.environ.update({
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
    "GIT_CONFIG_VALUE_0": "AUTHORIZATION: basic " + _basic,
})

if not os.path.exists(REPO_DIR):
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
subprocess.run(["git", "-C", REPO_DIR, "pull", "-q", "--ff-only"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO_DIR], check=True)
if REPO_DIR + "/src" not in sys.path:
    sys.path.insert(0, REPO_DIR + "/src")  # the running kernel does not see a fresh editable install
os.chdir(REPO_DIR)
print(PLATFORM, "| commit", subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                           capture_output=True, text=True, check=True).stdout.strip())
