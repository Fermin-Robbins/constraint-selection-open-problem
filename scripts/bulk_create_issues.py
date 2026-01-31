#!/usr/bin/env python3
import sys, subprocess, yaml, textwrap

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout.strip()

def ensure_label(repo, name, color, description):
    # Try create; if exists, ignore
    try:
        run(["gh","label","create",name,"--repo",repo,"--color",color,"--description",description])
        print(f"Created label: {name}")
    except Exception as e:
        # Could be "already exists" or permission; we attempt an edit to set fields
        try:
            run(["gh","label","edit",name,"--repo",repo,"--color",color,"--description",description])
            print(f"Updated label: {name}")
        except Exception:
            print(f"Label exists or cannot be modified: {name}")

def create_issue(repo, title, body, labels):
    cmd = ["gh","issue","create","--repo",repo,"--title",title,"--body",body]
    for lab in labels:
        cmd += ["--label", lab]
    out = run(cmd)
    print(f"Created issue: {title}\n{out}\n")

def main():
    if len(sys.argv) < 3:
        print("Usage: bulk_create_issues.py OWNER/REPO plan/github_issues.yaml")
        sys.exit(1)

    repo = sys.argv[1]
    plan_path = sys.argv[2]

    with open(plan_path, "r", encoding="utf-8") as f:
        plan = yaml.safe_load(f)

    # Ensure labels
    for lab in plan.get("labels", []):
        ensure_label(repo, lab["name"], lab["color"], lab.get("description",""))

    # Create issues
    for issue in plan.get("issues", []):
        create_issue(repo, issue["title"], issue["body"], issue.get("labels", []))

if __name__ == "__main__":
    main()
