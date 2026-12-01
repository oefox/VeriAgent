# 发布 VeriAgent 到 GitHub

本文以 `D:\auto_test` 为例。不要提交 `.env`、`.venv`、`results/`、日志或密钥。

## 1. 上传前检查

```powershell
cd D:\auto_test

git init
git branch -M main
git add .

# 确认这些文件没有被加入暂存区
git check-ignore .env .venv results
git status --short
```

PowerShell 下再检查一次暂存文件：

```powershell
git ls-files | Select-String -Pattern '\.env$|\.venv|results/|\.log$'
```

正常情况下应该没有输出。

再扫描明显的 Key 模式：

```powershell
git grep -n -I -E "sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH) PRIVATE KEY"
```

如果没有匹配，继续提交：

```powershell
git commit -m "Initial VeriAgent platform"
```

## 2. 在 GitHub 创建空仓库

浏览器打开 GitHub：

1. New repository
2. 名称建议：`VeriAgent`
3. 选择 Public 或 Private
4. 不要勾选自动创建 README、.gitignore、License
5. Create repository

然后复制仓库地址，例如：

```text
https://github.com/<your-name>/VeriAgent.git
```

## 3. 关联远程并推送

HTTPS：

```powershell
cd D:\auto_test
git remote add origin https://github.com/<your-name>/VeriAgent.git
git push -u origin main
```

SSH：

```powershell
git remote add origin git@github.com:<your-name>/VeriAgent.git
git push -u origin main
```

GitHub 现在要求用 Personal Access Token 或 SSH，不能再直接用账号密码推送。

## 4. 使用 GitHub CLI（推荐）

安装并登录：

```powershell
winget install --id GitHub.cli
gh auth login
```

创建并推送：

```powershell
cd D:\auto_test
gh repo create VeriAgent --private --source=. --remote=origin --push
```

要公开仓库就把 `--private` 改成 `--public`。

## 5. CI

仓库已包含：

```text
.github/workflows/tests.yml
```

每次 push / pull request 会在 Ubuntu + Python 3.14 上安装依赖并运行离线测试。

当前 CI 不设置 LLM Key，因此真实 LLM 评测会跳过。如果要跑真实评测，在 GitHub
Repository Settings → Secrets and variables → Actions 添加 `EVAL_API_KEY`，
并在工作流里显式设置：

```yaml
env:
  RUN_LLM_EVALS: "1"
  EVAL_API_KEY: ${{ secrets.EVAL_API_KEY }}
```

不要把 Key 直接写进 YAML。

## 6. 如果 Key 被误提交

```powershell
git rm --cached .env
git commit -m "Remove local environment file"
```

然后立即轮换该 Key。仅从最新提交删除不能清除 Git 历史中的旧值。

## 7. 和 AgentQA 分开上传

VeriAgent 仓库只包含通用平台。AgentQA 的适配器、用例和结果在 AgentQA 项目自己的
`evaluation/` 目录，应单独上传或保持私有，不要合并进 VeriAgent 仓库。
