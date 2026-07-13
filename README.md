# INKSTONE AI Learning Workbench

INKSTONE 是一个本地运行的个性化 AI 学习工作台，支持学生画像构建、知识图谱学习路径规划、AI 内容生成、智能答疑、能力评估和本地知识库 RAG。

## Features

- FastAPI 后端服务
- DeepSeek / 讯飞星火双模型接入
- SSE 流式内容生成与智能答疑
- 学生画像构建与持久化
- 人工智能导论知识图谱与个性化路径规划
- 本地知识库 RAG，支持 PDF、Markdown、Word、TXT
- PyInstaller Windows 单文件打包

## Run

开发模式下双击：

```bat
start.bat
```

或手动运行：

```bat
python -m pip install -r requirements.txt
python server.py
```

默认访问：

```text
http://127.0.0.1:8080
```

## Build EXE

```bat
build-exe.bat
```

打包产物会生成到 `dist/INKSTONE.exe`。`dist/` 为生成目录，不纳入 Git 管理。

## Notes

- `data/config.yaml` 只保存空模板配置，API Key 不会随仓库提交。
- `data/profile.json` 和 `data/knowledge_base/` 是用户运行时数据，已加入 `.gitignore`。
- 当前仓库保留 `frontend/dist` 构建产物；如果后续恢复前端源码，可继续补充前端工程配置。
