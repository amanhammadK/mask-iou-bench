# medimage-seg

Medical image preprocessing with grayscale conversion, edge detection, and thresholding

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your credentials
python main.py
```


## Tools

- **preprocess** — Preprocess image for analysis
- **detect_edges** — Detect edges in image

## Docker

```bash
docker build -t medimage-seg .
docker run -p 8080:8080 --env-file .env medimage-seg
```

## Health Check

```bash
curl http://localhost:8080/health
```

## API

Connect via MCP protocol:
- **SSE endpoint:** `http://localhost:8080/sse`
- **Message endpoint:** `http://localhost:8080/message`

## License

MIT
