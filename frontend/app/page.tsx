"use client";

import { useEffect, useMemo, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type Signal = {
  id: string;
  name: string;
  score: number;
  explanation: string;
};

type Analysis = {
  id: number;
  filename: string;
  ai_share: number;
  confidence: number;
  verdict: "real" | "edited" | "ai" | "inconclusive";
  policy: "pass" | "mark" | "manual_review" | "block";
  summary: string;
  signals: Signal[];
  metadata: {
    camera: string | null;
    software: string | null;
    datetime: string | null;
    c2pa: string;
    anomalies: string[];
    editor_detected: boolean;
    ai_tool_detected: boolean;
  };
  duplicate: {
    match: boolean;
    distance: number | null;
    matched_filename: string | null;
    method: string | null;
  };
  heatmap_png_base64: string;
  sharpness: number;
  blurry: boolean;
  limitations: string;
};

type HistoryItem = {
  id: number;
  created_at: string;
  filename: string;
  ai_share: number;
  confidence: number;
  verdict: Analysis["verdict"];
  policy: Analysis["policy"];
};

const VERDICTS: Record<Analysis["verdict"], string> = {
  real: "Реальное фото",
  edited: "Локальная правка",
  ai: "Признаки генерации",
  inconclusive: "Недостаточно данных",
};

const POLICIES: Record<Analysis["policy"], string> = {
  pass: "Пропустить",
  mark: "Пометить",
  manual_review: "На ручную проверку",
  block: "Отклонить",
};

export default function HomePage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [heat, setHeat] = useState(0.55);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Analysis | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [showJson, setShowJson] = useState(false);

  useEffect(() => {
    void loadHistory();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const json = useMemo(() => (result ? JSON.stringify(result, null, 2) : ""), [result]);

  async function loadHistory() {
    try {
      const response = await fetch(`${API}/api/v1/history`);
      if (!response.ok) return;
      const body = (await response.json()) as { items: HistoryItem[] };
      setHistory(body.items);
    } catch {
      setHistory([]);
    }
  }

  async function submit() {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${API}/api/v1/analyze`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body.detail || "Не удалось проверить файл.");
      }
      setResult(body as Analysis);
      await loadHistory();
    } catch (caught) {
      setResult(null);
      setError(caught instanceof Error ? caught.message : "Не удалось проверить файл.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app">
      <header className="top">
        <div>
          <h1 className="brand">
            photo<span>fraud</span>AI
          </h1>
          <p className="lede">
            Прототип проверки фото возврата: метаданные, повтор снимка, спектр и карта
            неоднородного JPEG-сжатия. Это не обученный детектор HoReCa.
          </p>
        </div>
      </header>

      <div className="layout">
        <section>
          <label
            className={drag ? "drop hot" : "drop"}
            onDragOver={(event) => {
              event.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDrag(false);
              const next = event.dataTransfer.files?.[0];
              if (next) {
                setFile(next);
                setResult(null);
              }
            }}
          >
            <strong>{file ? file.name : "Перетащите фото блюда"}</strong>
            <p>JPG, PNG или WebP, до 15 МБ</p>
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              hidden
              onChange={(event) => {
                const next = event.target.files?.[0] || null;
                setFile(next);
                setResult(null);
              }}
            />
          </label>

          <div className="actions">
            <button type="button" disabled={!file || busy} onClick={() => void submit()}>
              {busy ? "Считаем признаки…" : "Проверить фото"}
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setFile(null);
                setResult(null);
                setError(null);
              }}
            >
              Сбросить
            </button>
          </div>
          {error ? <p className="error">{error}</p> : null}

          {result && preview ? (
            <article className="card result" style={{ marginTop: 16 }}>
              <div className="badge-row">
                <span className={`badge tone-${result.verdict}`}>{VERDICTS[result.verdict]}</span>
                <span className={`policy tone-${result.policy}`}>{POLICIES[result.policy]}</span>
              </div>
              <div className="score-row" style={{ marginTop: 12 }}>
                <div className="score">{result.ai_share}</div>
                <div>
                  <strong>подозрительность из 100</strong>
                  <p className="hint">уверенность {Math.round(result.confidence * 100)}%</p>
                </div>
              </div>
              <p className="summary">{result.summary}</p>

              <div className="stage">
                <img src={preview} alt="Загруженное фото" />
                <img
                  className="heat"
                  alt="Тепловая карта ошибок сжатия"
                  style={{ opacity: heat }}
                  src={`data:image/png;base64,${result.heatmap_png_base64}`}
                />
              </div>
              <label className="slider">
                <span>Карта</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={heat}
                  onChange={(event) => setHeat(Number(event.target.value))}
                />
              </label>
              <p className="note">
                Тепловая карта — это карта неоднородного JPEG-сжатия (Error Level Analysis), а не
                Grad-CAM обученной сети. Яркие зоны — места, где ошибка сжатия выше, чем рядом.
              </p>

              <div className="grid">
                {result.signals.map((signal) => (
                  <article className="signal" key={signal.id}>
                    <header>
                      <h3>{signal.name}</h3>
                      <strong>{signal.score}</strong>
                    </header>
                    <p>{signal.explanation}</p>
                  </article>
                ))}
              </div>

              <dl className="facts">
                <div>
                  <dt>Камера</dt>
                  <dd>{result.metadata.camera || "нет в файле"}</dd>
                </div>
                <div>
                  <dt>ПО</dt>
                  <dd>{result.metadata.software || "не указано"}</dd>
                </div>
                <div>
                  <dt>C2PA</dt>
                  <dd>{result.metadata.c2pa === "manifest_present" ? "манифест найден" : "нет"}</dd>
                </div>
                <div>
                  <dt>Повтор</dt>
                  <dd>
                    {result.duplicate.match
                      ? `${result.duplicate.method}, Хэмминг ${result.duplicate.distance}`
                      : "не найден"}
                  </dd>
                </div>
              </dl>

              <div className="actions">
                <button type="button" className="secondary" onClick={() => setShowJson((open) => !open)}>
                  {showJson ? "Скрыть JSON" : "Показать JSON"}
                </button>
              </div>
              {showJson ? <pre>{json}</pre> : null}
              <p className="note">{result.limitations}</p>
            </article>
          ) : null}
        </section>

        <aside className="card side">
          <h2>История проверок</h2>
          <p className="hint">Повтор того же снимка сравнивается с этими хешами.</p>
          <div className="history">
            {history.length === 0 ? <p className="hint">Пока пусто.</p> : null}
            {history.map((item) => (
              <div className="history-item" key={item.id}>
                <div>
                  <strong>{item.filename}</strong>
                  <small style={{ display: "block" }}>
                    {item.created_at} · {VERDICTS[item.verdict]}
                  </small>
                </div>
                <span>{item.ai_share}</span>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </main>
  );
}
