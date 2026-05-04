"""
api_server.py
本地端侧服务入口。Extension 通过 HTTP localhost 调用。
"""

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

# 复用现有 Pipeline，但新增 sentence 级接口
# 注意：你需要在 pipeline.py 的 RosiePipeline 中新增 process_sentence 方法
from pipeline import RosiePipeline

app = FastAPI(title="Compvisec Local Engine", version="0.2.0")

# 全局单例（模型常驻内存）
pipeline = RosiePipeline()


class AnalyzeRequest(BaseModel):
    text: str                          # 单个 sentence（Extension 切分后发送）
    context: List[str] = []            # 前 N 轮对话历史
    jurisdiction: str = "us-ccpa"      # 法域
    client_timestamp: Optional[int] = None  # Extension 侧时间戳，用于延迟计算


class AnalyzeResponse(BaseModel):
    entities: List[dict]               # PII 实体列表
    risk_level: str                    # safe / low / medium / high
    risk_score: float                  # 0.0 - 1.0
    reasons: List[str]                 # 风险原因
    suggestions: List[str]             # 改写建议
    latency_ms: float                  # 服务端处理延迟


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    import time
    t0 = time.perf_counter()
    
    # 调用 Pipeline 的 sentence 级处理（你需要在 RosiePipeline 中实现）
    result = pipeline.process_sentence(
        text=req.text,
        context=req.context,
        jurisdiction=req.jurisdiction,
    )
    
    latency = (time.perf_counter() - t0) * 1000
    
    return AnalyzeResponse(
        entities=[e.__dict__ for e in result.entities],
        risk_level=result.risk_level.name.lower(),
        risk_score=result.risk_score,
        reasons=result.reasons,
        suggestions=result.suggestions,
        latency_ms=round(latency, 2),
    )


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.2.0"}


if __name__ == "__main__":
    # 默认端口 8848，Extension 中配置对应地址
    uvicorn.run(app, host="127.0.0.1", port=8848, log_level="info")