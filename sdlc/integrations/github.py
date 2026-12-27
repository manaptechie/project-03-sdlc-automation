"""Publish a verified delivery bundle as a draft pull request."""
import hashlib
import re
from urllib.parse import quote

import requests

from ..config import integration_setting
from ..persistence import read_json, write_json
from .factory import IntegrationConfigError


def draft_pull_request(bundle):
    repo = integration_setting("GITHUB_REPOSITORY")
    base = integration_setting("GITHUB_BASE_BRANCH")
    token = integration_setting("GITHUB_TOKEN")
    if not token or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", repo) or not base:
        raise IntegrationConfigError("Configure the GitHub repository, base branch and token first")
    base_id = hashlib.sha256(base.encode()).hexdigest()[:12]
    branch = f"sdlc-delivery/{bundle['id']}-{base_id}"
    root = "https://api.github.com/repos/" + repo
    headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"}

    def request(method, path, *, missing=False, **kwargs):
        try:
            response = requests.request(method, root + path, headers=headers, timeout=20,
                                        allow_redirects=False, **kwargs)
            if missing and response.status_code == 404:
                return None
            if not response.ok or response.is_redirect:
                raise ValueError(f"GitHub returned HTTP {response.status_code}. Check repository access and retry.")
            return response.json()
        except requests.RequestException as error:
            raise ValueError("GitHub request failed. Check connectivity and retry.") from error

    owner = repo.split("/")[0]
    existing = request("GET", "/pulls", params={"head": f"{owner}:{branch}", "base": base, "state": "all"})
    if existing:
        pull = existing[0]
    else:
        if request("GET", "/git/ref/heads/" + quote(branch, safe="/"), missing=True) is None:
            base_ref = request("GET", "/git/ref/heads/" + quote(base, safe="/"))
            parent = base_ref["object"]["sha"]
            tree = request("GET", "/git/commits/" + parent)["tree"]["sha"]
            files = [{"path": f"generated/{bundle['id']}/{name}", "mode": "100644",
                      "type": "blob", "content": content} for name, content in bundle["files"].items()]
            tree = request("POST", "/git/trees", json={"base_tree": tree, "tree": files})["sha"]
            commit = request("POST", "/git/commits", json={
                "message": "Add SDLC engineering bundle", "tree": tree, "parents": [parent],
            })["sha"]
            request("POST", "/git/refs", json={"ref": "refs/heads/" + branch, "sha": commit})
        pull = request("POST", "/pulls", json={
            "title": "Review generated SDLC changes", "head": branch, "base": base, "draft": True,
            "body": "Stage approvals and isolated test checks passed in the workbench. Review files before merging."
                    + ("\n\nThis bundle contains simulated classroom artifacts." if bundle.get("simulated") else ""),
        })
    return {"url": pull["html_url"], "number": pull["number"], "repository": repo,
            "status": pull.get("state", "open"), "draft": pull.get("draft", True), "branch": branch}


def mock_pull_request(project_path, bundle):
    path = project_path / "github" / "repository.json"
    repository = read_json(path) if path.exists() else {"branches": {}, "commits": {}, "pulls": {}}
    key = bundle["id"]
    if key not in repository["pulls"]:
        branch = "sdlc-delivery/" + key
        commit = "mock-" + key
        repository["branches"][branch] = {"head": commit, "base": "main"}
        repository["commits"][commit] = {"files": bundle["files"], "message": "Add SDLC engineering bundle"}
        repository["pulls"][key] = {
            "number": len(repository["pulls"]) + 1, "branch": branch, "commit": commit,
            "repository": "local classroom", "status": "open", "draft": True, "checks": "passed",
            "merged": False,
            "simulated": bundle.get("simulated", False),
        }
        write_json(path, repository)
    return repository["pulls"][key]
