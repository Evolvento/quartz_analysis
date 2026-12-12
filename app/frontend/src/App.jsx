import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, BarChart3, BrainCircuit, CalendarDays, ChevronLeft, ChevronRight, Download, Edit3, Eraser, Eye, FileSpreadsheet, FolderOpen, History, ImagePlus, Minus, Pencil, Play, Redo2, RotateCcw, Save, Search, Settings, Undo2, X } from 'lucide-react';
import { appendHistoryStep, historyNavigationTarget, historyStageKey } from './historyNavigation.mjs';
import './styles.css';

const API_URL = (import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? '/api' : '')).replace(/\/+$/, '');

function formatDateTime(value) {
  if (!value) return 'дата не указана';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'дата не указана';
  return new Intl.DateTimeFormat('ru-RU', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

function operationDetails(step) {
  const settings = step?.settings || {};
  const stats = step?.stats || {};
  const parts = [];
  const minimum = Number(settings.min_grain_size_um ?? step?.min_grain_size_um);
  if (Number.isFinite(minimum) && minimum > 0) parts.push(`мин. диаметр ${minimum.toLocaleString('ru-RU')} мкм`);
  const sensitivity = Number(settings.probability_sensitivity ?? settings.segmentation_sensitivity);
  if (Number.isFinite(sensitivity)) parts.push(`чувствительность ${sensitivity.toFixed(2)}`);
  const removedBranches = Number(stats.removed_skeleton_pixels);
  if (Number.isFinite(removedBranches) && removedBranches > 0) parts.push(`удалено ${removedBranches.toLocaleString('ru-RU')} px ветвей`);
  const mergedSmall = Number(stats.merged_small_grains ?? stats.filled_small_grains);
  if (Number.isFinite(mergedSmall) && mergedSmall > 0) parts.push(`объединено мелких зёрен: ${mergedSmall}`);
  const changed = Number(stats.changed_pixels);
  if (Number.isFinite(changed) && changed > 0) parts.push(`изменено ${changed.toLocaleString('ru-RU')} px`);
  return parts.join(' · ');
}

function normalizedText(value) {
  return String(value || '').trim().toLocaleLowerCase('ru-RU');
}

function analysisPreviewUrl(item) {
  if (item?.files_available === false) return '';
  return item?.grain_map_url || item?.current_mask_url || item?.prepared_image_url || item?.raw_mask_url || '';
}

function statusLabel(status, calculated) {
  if (calculated) return 'рассчитан';
  const labels = {
    ecpn: 'сегментация',
    prune: 'обрезка',
    remove_cracks: 'трещины удалены',
    complete: 'достроен',
    threshold_ecpn: 'чувствительность ECPN',
    one_click: 'подготовка границ',
    grain_map: 'карта зёрен',
    calculate: 'рассчитан',
    manual: 'ручная правка',
  };
  return labels[status] || status || 'сохранён';
}

function modelStatusLabel(status) {
  const labels = {
    active: 'Активная',
    candidate: 'Кандидат',
    archived: 'Архив',
    queued: 'В очереди',
    running: 'Выполняется',
    completed: 'Завершена',
    requires_trainer: 'Нужен train-скрипт',
    queued_without_worker: 'Очередь недоступна',
    failed: 'Ошибка',
  };
  return labels[status] || status || 'Не указано';
}

function modelInputTypeLabel(inputType) {
  const labels = {
    single: 'одно изображение',
    multi_7: '7 изображений',
    variable: 'переменное число изображений',
    set: 'set-модель',
  };
  return labels[inputType] || inputType || 'не указано';
}

function trainingJobLabel(jobType) {
  const labels = {
    fine_tune: 'Дообучение',
    retrain: 'Переобучение',
  };
  return labels[jobType] || jobType || 'Задача обучения';
}

function datasetSourceLabel(source) {
  const labels = {
    approved_analyses: 'утвержденные анализы',
    manual_masks: 'ручные маски',
    folder: 'папка с данными',
  };
  return labels[source] || source || 'источник не указан';
}

function jobProgressStageLabel(stage) {
  const labels = {
    queued: 'в очереди',
    starting: 'запуск',
    dataset: 'сбор данных',
    prepare: 'подготовка',
    train: 'обучение',
    validate: 'проверка',
    completed: 'завершено',
    requires_trainer: 'нужен train-скрипт',
    queued_without_worker: 'очередь недоступна',
  };
  return labels[stage] || stage || 'в очереди';
}

function modelDiagnosticLabel(key) {
  const labels = {
    single: 'Одиночный вход',
    multi_7: 'Мультивход 7 изображений',
    model_code: 'Код модели',
    runtime: 'PyTorch runtime',
  };
  return labels[key] || key;
}

function compactPath(value) {
  if (!value) return 'не указан';
  const parts = String(value).split(/[\\/]+/).filter(Boolean);
  return parts.length > 3 ? `.../${parts.slice(-3).join('/')}` : String(value);
}

function boundedNumber(value, fallback, min, max) {
  if (value === '' || value === null || value === undefined) return fallback;
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return fallback;
  return Math.max(min, Math.min(max, numeric));
}

const QUALITY_SECTION_DEFINITIONS = [
  {
    key: 'ecpn',
    label: 'ECPN',
    fields: [
      ['threshold', 'Порог бинаризации', (value) => Number(value).toFixed(2)],
      ['mean_boundary_strength', 'Средняя сила на границах', (value) => Number(value).toFixed(3)],
      ['weak_boundary_pct', 'Слабых пикселей границ', (value) => `${Number(value).toFixed(2)}%`],
      ['near_threshold_pct', 'Пикселей около порога', (value) => `${Number(value).toFixed(2)}%`],
      ['mean_batch_support_pct', 'Средняя поддержка партий', (value) => `${Number(value).toFixed(2)}%`],
      ['multi_batch_boundary_pct', 'Границ с поддержкой нескольких партий', (value) => `${Number(value).toFixed(2)}%`],
      ['batch_count', 'Обработано партий'],
      ['roi_mean_strength', 'Средняя сила в ROI', (value) => Number(value).toFixed(3)],
    ],
  },
  {
    key: 'geometry',
    label: 'Геометрия',
    fields: [
      ['boundary_density_pct', 'Плотность границ', (value) => `${Number(value).toFixed(2)}%`],
      ['open_endpoints', 'Открытых концов'],
      ['connected_components', 'Связных фрагментов'],
      ['junctions', 'Узлов ветвления'],
      ['closed_regions', 'Найдено замкнутых областей'],
      ['accepted_grains', 'Оставлено зёрен после фильтра'],
      ['rejected_small_grains', 'Исключено по минимальному размеру'],
      ['min_grain_size_um', 'Минимальный диаметр фильтра', (value) => `${Number(value).toFixed(1)} мкм`],
      ['bridges_added', 'Достроено соединений'],
      ['bridge_pixels_added', 'Добавлено пикселей'],
      ['removed_branch_pixels', 'Удалено пикселей ветвей'],
      ['step_change_pct', 'Изменено за шаг', (value) => `${Number(value).toFixed(2)}%`],
      ['technical_regions', 'Технических областей RAG'],
      ['merged_regions', 'Итоговых областей RAG'],
      ['rag_edges_merged', 'Объединено рёбер RAG'],
    ],
  },
  {
    key: 'roi',
    label: 'Рабочая область',
    fields: [
      ['area_px', 'Площадь ROI', (value) => `${Math.round(Number(value)).toLocaleString('ru-RU')} px`],
      ['area_um2', 'Площадь ROI', (value) => `${Number(value).toFixed(2)} мкм²`],
      ['coverage_pct', 'Покрыто кадрами', (value) => `${Number(value).toFixed(2)}%`],
      ['min_coverage_frames', 'Мин. кадров на пиксель'],
      ['mean_coverage_frames', 'Среднее покрытие', (value) => `${Number(value).toFixed(2)} кадра`],
      ['coverage_at_least_7_pct', 'Покрыто не менее 7 кадрами', (value) => `${Number(value).toFixed(2)}%`],
      ['holes', 'Дыр в ROI'],
      ['included_edge_grains', 'Включено краевых зёрен'],
    ],
  },
  {
    key: 'manual',
    label: 'Ручные правки',
    fields: [
      ['added_pixels', 'Добавлено пикселей'],
      ['removed_pixels', 'Удалено пикселей'],
      ['split_operations', 'Разделений'],
      ['merge_operations', 'Объединений'],
      ['excluded_grains', 'Исключено зёрен'],
      ['changed_pct', 'Изменено вручную', (value) => `${Number(value).toFixed(3)}%`],
    ],
  },
];

function normalizeQualityControl(qualityControl, legacyConfidence) {
  if (qualityControl && typeof qualityControl === 'object' && Object.keys(qualityControl).length) return qualityControl;
  if (!legacyConfidence || typeof legacyConfidence !== 'object' || !Object.keys(legacyConfidence).length) return null;
  const legacyMetrics = legacyConfidence.metrics || {};
  return {
    version: 1,
    status: 'unavailable',
    issues: [{ code: 'legacy_analysis', level: 'warning', message: 'Это старый анализ: полные показатели ECPN для него не сохранялись.' }],
    ecpn: {},
    geometry: {
      boundary_density_pct: legacyMetrics.boundary_density_pct ?? null,
      open_endpoints: legacyMetrics.endpoints ?? null,
      connected_components: legacyMetrics.components ?? null,
      junctions: legacyMetrics.junctions ?? null,
      step_change_pct: legacyMetrics.change_pct ?? null,
    },
    roi: {},
    manual: {},
  };
}

function qualityStatusLabel(status) {
  const labels = { ok: 'проверено', warning: 'требует внимания', critical: 'критично', unavailable: 'нет полных данных' };
  return labels[status] || labels.unavailable;
}

function QualityBadge({ qualityControl, legacyConfidence }) {
  const quality = normalizeQualityControl(qualityControl, legacyConfidence);
  if (!quality) return null;
  const status = quality.status || 'unavailable';
  const issues = Array.isArray(quality.issues) ? quality.issues.length : 0;
  return <small className={`qualityBadge quality-${status}`}>{status === 'ok' ? 'проверено' : issues ? `${issues} замеч.` : qualityStatusLabel(status)}</small>;
}

function QualityControlBlock({ qualityControl, legacyConfidence }) {
  const quality = normalizeQualityControl(qualityControl, legacyConfidence);
  if (!quality) return null;
  const status = quality.status || 'unavailable';
  const issues = Array.isArray(quality.issues) ? quality.issues : [];
  return (
    <section className={`qualityControl quality-${status}`} aria-label="Контроль качества">
      <header><strong>Контроль качества</strong><span>{qualityStatusLabel(status)}</span></header>
      {issues.length > 0 && (
        <ul className="qualityIssues">
          {issues.map((issue, index) => <li className={`qualityIssue quality-${issue?.level || 'warning'}`} key={`${issue?.code || 'issue'}-${index}`}>{issue?.message || 'Найдено отклонение.'}</li>)}
        </ul>
      )}
      <div className="qualitySections">
        {QUALITY_SECTION_DEFINITIONS.map((section) => {
          const values = quality?.[section.key] || {};
          const rows = section.fields.filter(([key]) => values[key] !== null && values[key] !== undefined);
          if (!rows.length) return null;
          return (
            <section className="qualitySection" key={section.key}>
              <h3>{section.label}</h3>
              <dl>{rows.map(([key, label, formatter]) => <React.Fragment key={key}><dt>{label}</dt><dd>{formatter ? formatter(values[key]) : Number(values[key]).toLocaleString('ru-RU')}</dd></React.Fragment>)}</dl>
            </section>
          );
        })}
      </div>
    </section>
  );
}

function describeStage(operation, isCurrent) {
  const descriptions = {
    ecpn: 'Маска после автоматической сегментации. На этом этапе важно проверить, не пропущены ли реальные границы зерен.',
    prune: 'Удалены незамкнутые ветви, а замкнутые области меньше заданного диаметра объединены с одним соседом через наиболее слабую границу.',
    remove_cracks: 'Удалены внутренние линии, похожие на трещины, чтобы они не дробили одно зерно на несколько областей.',
    complete: 'Геодезический A* соединяет разрывы по слабому следу полной карты ECPN, учитывает направление линии и не сглаживает существующую границу.',
    threshold_ecpn: 'Маска повторно построена из сохранённой карты силы ECPN без повторного запуска модели.',
    one_click: 'Сильные ответы ECPN приведены к непрерывным границам шириной около 3 px, короткие разрывы достроены по полной карте ответа, а висячие и незамкнутые ветви удалены. Это подготовленная маска: её можно исправить вручную перед отдельным расчётом.',
    grain_map: 'Новая техническая карта заново построена из полной карты силы ECPN методом RAG. Предыдущая маска остаётся в истории, но не является источником этого шага.',
    manual_edit: 'Маска после ручного рисования или стирания линий.',
    calculate: 'По текущей маске выделены и рассчитаны все зёрна, включая области у белого внешнего контура. Краевые зёрна сохраняются с отдельной отметкой.',
    manual_merge: 'Результат ручного объединения областей, ошибочно разделенных линией.',
    fill_small: 'Замкнутые области меньше заданного диаметра объединены с одним соседним зерном.',
    thin: 'Границы приведены к более тонкому виду для устойчивого выделения областей.',
  };
  const suffix = isCurrent ? ' Это текущий активный шаг обработки.' : '';
  return `${descriptions[operation] || 'Промежуточный результат выбранной операции обработки.'}${suffix}`;
}

const MIN_ZOOM = 1;
const MAX_ZOOM = 8;

function clampZoom(value) {
  return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, value));
}

function ZoomPane({ children, className = '', contentClassName = '', resetKey }) {
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const paneRef = useRef(null);
  const panRef = useRef(null);

  useEffect(() => {
    setView({ scale: 1, x: 0, y: 0 });
    panRef.current = null;
    setIsPanning(false);
  }, [resetKey]);

  useEffect(() => {
    const element = paneRef.current;
    if (!element) return undefined;

    function onWheel(event) {
      if (event.cancelable) event.preventDefault();
      const rect = element.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const factor = event.deltaY < 0 ? 1.16 : 1 / 1.16;
      setView((current) => {
        const nextScale = clampZoom(current.scale * factor);
        if (Math.abs(nextScale - 1) < 0.001) return { scale: 1, x: 0, y: 0 };
        const ratio = nextScale / current.scale;
        return {
          scale: nextScale,
          x: px - (px - current.x) * ratio,
          y: py - (py - current.y) * ratio,
        };
      });
    }

    element.addEventListener('wheel', onWheel, { passive: false });
    return () => element.removeEventListener('wheel', onWheel);
  }, []);

  function onPointerDownCapture(event) {
    if (event.button !== 2) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    panRef.current = {
      pointerId: event.pointerId,
      x: event.clientX,
      y: event.clientY,
    };
    setIsPanning(true);
  }

  function onPointerMove(event) {
    const pan = panRef.current;
    if (!pan || pan.pointerId !== event.pointerId) return;
    event.preventDefault();
    const dx = event.clientX - pan.x;
    const dy = event.clientY - pan.y;
    panRef.current = { ...pan, x: event.clientX, y: event.clientY };
    setView((current) => ({ ...current, x: current.x + dx, y: current.y + dy }));
  }

  function resetView() {
    setView({ scale: 1, x: 0, y: 0 });
    panRef.current = null;
    setIsPanning(false);
  }

  function stopPan(event) {
    if (panRef.current?.pointerId === event.pointerId) {
      panRef.current = null;
      setIsPanning(false);
    }
  }

  return (
    <div
      ref={paneRef}
      className={`zoomPane ${className}`.trim()}
      onPointerDownCapture={onPointerDownCapture}
      onPointerMove={onPointerMove}
      onPointerUp={stopPan}
      onPointerCancel={stopPan}
      onContextMenu={(event) => event.preventDefault()}
      onDoubleClick={resetView}
    >
      <div
        className={`zoomPaneContent ${isPanning ? 'isPanning' : ''} ${contentClassName}`.trim()}
        style={{ transform: `matrix(${view.scale}, 0, 0, ${view.scale}, ${view.x}, ${view.y})` }}
      >
        {children}
      </div>
    </div>
  );
}

async function loadGrayscaleArtifact(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Не удалось загрузить карту ECPN.');
  const bitmap = await createImageBitmap(await response.blob());
  const scratch = document.createElement('canvas');
  scratch.width = bitmap.width;
  scratch.height = bitmap.height;
  const context = scratch.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const pixels = new Uint8Array(bitmap.width * bitmap.height);
  for (let index = 0, offset = 0; index < pixels.length; index += 1, offset += 4) pixels[index] = rgba[offset];
  if (typeof bitmap.close === 'function') bitmap.close();
  return { width: scratch.width, height: scratch.height, pixels };
}

const PROBABILITY_COLOR_LUT = (() => {
  const output = new Uint8ClampedArray(256 * 3);
  for (let value = 0; value < 256; value += 1) {
    const normalized = value / 255;
    const offset = value * 3;
    if (normalized < 0.33) {
      const part = normalized / 0.33;
      output.set([0, Math.round(180 * part), Math.round(90 + 165 * part)], offset);
    } else if (normalized < 0.66) {
      const part = (normalized - 0.33) / 0.33;
      output.set([Math.round(255 * part), Math.round(180 + 75 * part), Math.round(255 * (1 - part))], offset);
    } else {
      const part = (normalized - 0.66) / 0.34;
      output.set([255, Math.round(255 * (1 - part)), 0], offset);
    }
  }
  return output;
})();

function ProbabilityPreview({
  probabilityUrl,
  agreementUrl,
  agreementStats,
  sensitivity,
  onSensitivityChange,
  onApply,
  assetUrl,
  busy,
  canApply,
  resetKey,
}) {
  const canvasRef = useRef(null);
  const [mode, setMode] = useState('heatmap');
  const [probabilityMap, setProbabilityMap] = useState(null);
  const [agreementMap, setAgreementMap] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState('');

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setLoadError('');
    setProbabilityMap(null);
    setAgreementMap(null);
    setMode('heatmap');
    const canvas = canvasRef.current;
    if (canvas) {
      canvas.width = 1;
      canvas.height = 1;
    }

    loadGrayscaleArtifact(assetUrl(probabilityUrl))
      .then((probability) => {
        if (!cancelled) setProbabilityMap(probability);
      })
      .catch((error) => {
        if (!cancelled) setLoadError(error?.message || 'Не удалось показать карту ECPN.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    if (agreementUrl) {
      loadGrayscaleArtifact(assetUrl(agreementUrl))
        .then((agreement) => {
          if (!cancelled) setAgreementMap(agreement);
        })
        .catch(() => {
          if (!cancelled) setAgreementMap(null);
        });
    }
    return () => { cancelled = true; };
  }, [probabilityUrl, agreementUrl, resetKey]);

  const renderThreshold = mode === 'binary' ? 1 - Number(sensitivity) : null;

  useEffect(() => {
    const source = mode === 'agreement' ? agreementMap : probabilityMap;
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    if (!source) {
      canvas.width = 1;
      canvas.height = 1;
      return undefined;
    }
    let cancelled = false;
    let animation = null;
    const timer = window.setTimeout(() => {
      animation = window.requestAnimationFrame(() => {
        if (cancelled) return;
        canvas.width = source.width;
        canvas.height = source.height;
        const context = canvas.getContext('2d');
        const output = context.createImageData(source.width, source.height);
        const thresholdByte = Math.round(Math.max(0.05, Math.min(0.95, Number(renderThreshold) || 0.5)) * 255);
        for (let index = 0, offset = 0; index < source.pixels.length; index += 1, offset += 4) {
          const value = source.pixels[index];
          if (mode === 'binary') {
            const visible = value >= thresholdByte ? 255 : 0;
            output.data[offset] = visible;
            output.data[offset + 1] = visible;
            output.data[offset + 2] = visible;
          } else {
            const colorOffset = value * 3;
            output.data[offset] = PROBABILITY_COLOR_LUT[colorOffset];
            output.data[offset + 1] = PROBABILITY_COLOR_LUT[colorOffset + 1];
            output.data[offset + 2] = PROBABILITY_COLOR_LUT[colorOffset + 2];
          }
          output.data[offset + 3] = 255;
        }
        context.putImageData(output, 0, 0);
      });
    }, mode === 'binary' ? 100 : 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      if (animation !== null) window.cancelAnimationFrame(animation);
    };
  }, [agreementMap, mode, probabilityMap, renderThreshold]);

  const agreementAvailable = Boolean(agreementMap && agreementStats?.available !== false);

  useEffect(() => {
    if (mode !== 'agreement' || agreementAvailable) return;
    const canvas = canvasRef.current;
    if (canvas) {
      canvas.width = 1;
      canvas.height = 1;
    }
    setMode('heatmap');
  }, [agreementAvailable, mode]);

  return (
    <div className="probabilityPreview">
      <div className="probabilityToolbar">
        <div className="probabilityModes" role="group" aria-label="Режим карты ECPN">
          <button type="button" className={mode === 'heatmap' ? 'activeTool' : 'secondaryButton'} onClick={() => setMode('heatmap')}>Тепловая карта</button>
          <button type="button" className={mode === 'binary' ? 'activeTool' : 'secondaryButton'} onClick={() => setMode('binary')}>Бинарный просмотр</button>
          {agreementAvailable && <button type="button" className={mode === 'agreement' ? 'activeTool' : 'secondaryButton'} onClick={() => setMode('agreement')}>Согласованность партий</button>}
        </div>
        {mode !== 'binary' && <div className="heatmapLegend" aria-label="Шкала силы ответа"><span>0</span><i /><span>1</span></div>}
      </div>
      <ZoomPane className="probabilityZoomPane" resetKey={`${resetKey}-${mode}`}>
        {loading && <div className="probabilityMessage">Загружаю карту…</div>}
        {loadError && <div className="probabilityMessage probabilityError">{loadError}</div>}
        <canvas ref={canvasRef} className={loading || loadError ? 'isHidden' : ''} aria-label="Карта силы ответа ECPN" />
      </ZoomPane>
      <div className="probabilityControls">
        <label>
          <span>Чувствительность: <strong>{Number(sensitivity).toFixed(2)}</strong> · внутренний порог модели: <strong>{(1 - Number(sensitivity)).toFixed(2)}</strong></span>
          <input type="range" min="0.05" max="0.95" step="0.01" value={sensitivity} onChange={(event) => onSensitivityChange(Number(event.target.value))} />
        </label>
        <button type="button" onClick={onApply} disabled={!canApply || busy || loading || Boolean(loadError)}>Применить чувствительность к маске</button>
        {agreementStats && (
          <p>
            {agreementStats.available
              ? `Партий: ${agreementStats.batch_count || 0}; средняя поддержка: ${agreementStats.mean_support_pct ?? '—'}%.`
              : 'Для этого режима ECPN нет независимых карт партий.'}
          </p>
        )}
      </div>
    </div>
  );
}

function smoothChartPath(points) {
  if (!points.length) return '';
  if (points.length === 1) return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;

  const commands = [`M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`];
  for (let index = 0; index < points.length - 1; index += 1) {
    const current = points[index];
    const next = points[index + 1];
    const previous = points[index - 1] || current;
    const afterNext = points[index + 2] || next;
    const cp1x = current.x + (next.x - previous.x) / 6;
    const cp1y = current.y + (next.y - previous.y) / 6;
    const cp2x = next.x - (afterNext.x - current.x) / 6;
    const cp2y = next.y - (afterNext.y - current.y) / 6;
    commands.push(
      `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${next.x.toFixed(2)} ${next.y.toFixed(2)}`,
    );
  }
  return commands.join(' ');
}

function DistributionChart({ rows, variant = 'classic' }) {
  const items = (rows || []).filter((row) => Number(row.count || 0) > 0 || Number(row.share || 0) > 0);
  if (!items.length) return null;
  const isDashboard = variant === 'dashboard';

  const points = items.map((row, index) => {
    const x = ((index + 0.5) / items.length) * 100;
    const y = 100 - Math.max(0, Math.min(100, Number(row.share || 0) * 100));
    return { x, y };
  });
  const curvePath = smoothChartPath(points);

  return (
    <div className={`distributionFigure ${isDashboard ? 'dashboardDistributionFigure' : ''}`.trim()}>
      <div className="distributionYAxisLabel">Количество зерен, %</div>
      <div className="distributionChart">
        <div className="distributionScale" aria-hidden="true">
          {[100, 80, 60, 40, 20, 0].map((tick) => <span key={tick}>{tick}</span>)}
        </div>
        <div className="distributionPlot">
          <div className="distributionGrid" aria-hidden="true" />
          <svg className="distributionCurve" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <path d={curvePath} />
          </svg>
          <div className="distributionBars" style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))` }}>
            {items.map((row, index) => {
              const value = Math.max(0, Math.min(100, Number(row.share || 0) * 100));
              return (
                <div className="distributionBarGroup" key={`${row.label}-${row.range}-${index}`}>
                  <strong className="distributionPercent">{value.toFixed(1)}%</strong>
                  <div className="distributionBarTrack">
                    <i style={{ height: `${Math.max(2, value)}%` }} />
                  </div>
                  <span className="distributionCount">{row.count || 0} зерен</span>
                </div>
              );
            })}
          </div>
        </div>
        <div className="distributionXAxis" style={{ gridTemplateColumns: `repeat(${items.length}, minmax(0, 1fr))` }}>
          {items.map((row, index) => (
            <span key={`${row.label}-${row.range}-${index}`}>{row.range || row.label}</span>
          ))}
        </div>
      </div>
      <div className="distributionXAxisLabel">Средний размер зерна, мм</div>
    </div>
  );
}

const PROGRESS_TASK_META = {
  process: {
    label: 'Работа ECPN',
    detail: 'Сегментация, выравнивание и подготовка результатов',
  },
  complete: {
    label: 'Достраивание границ',
    detail: 'Поиск разрывов и соединение ветвей маски',
  },
  threshold_ecpn: {
    label: 'Чувствительность ECPN',
    detail: 'Построение новой маски из сохранённой карты ответа',
  },
  prune: {
    label: 'Удаление ветвей',
    detail: 'Обрезка коротких лишних ветвей',
  },
  remove_cracks: {
    label: 'Удаление трещин',
    detail: 'Фильтрация внутренних линий и артефактов',
  },
  calculate: {
    label: 'Расчет зерен',
    detail: 'Выделение областей и сбор статистики',
  },
  reprocess: {
    label: 'Пересчет вариантов',
    detail: 'Повторная обработка с текущими настройками',
  },
  manual_merge: {
    label: 'Ручное объединение',
    detail: 'Обновление маски после выбранных зерен',
  },
  manual_edit: {
    label: 'Сохранение ручной правки',
    detail: 'Применение нарисованных и стёртых линий к маске',
  },
  grain_map: {
    label: 'Построение новой карты RAG',
    detail: 'Создание технических областей и графовое объединение по силе ECPN',
  },
  one_click: {
    label: 'Автоматическая подготовка границ',
    detail: 'Сильные границы, достраивание разрывов и удаление незамкнутых ветвей',
  },
};

function formatDurationMs(ms) {
  const totalSeconds = Math.max(0, Math.ceil(ms / 1000));
  if (totalSeconds <= 0) return 'завершается...';
  if (totalSeconds < 60) return `примерно ${totalSeconds} с`;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return seconds ? `примерно ${minutes} мин ${seconds} с` : `примерно ${minutes} мин`;
}

function ProgressToast({ task, tick, hasError }) {
  if (!task) return null;
  const now = task.done ? (task.finishedAt || Date.now()) : Date.now() + tick * 0;
  const elapsedMs = Math.max(0, now - task.startedAt);
  const waitingForModel = !task.done && elapsedMs >= task.estimatedMs;
  const rawPercent = task.done ? 100 : Math.min(88, Math.max(6, Math.round((elapsedMs / Math.max(1000, task.estimatedMs)) * 88)));
  const remainingText = task.done
    ? 'готово'
    : waitingForModel
      ? 'Модель продолжает обработку. Это не зависание: время зависит от размера и числа кадров.'
      : formatDurationMs(Math.max(0, task.estimatedMs - elapsedMs));

  return (
    <div className={`progressToast ${hasError ? 'hasError' : ''} ${waitingForModel ? 'isWaiting' : ''}`.trim()} role="status" aria-live="polite">
      <div className="progressToastHeader">
        <Activity size={18} />
        <div>
          <strong>{task.label}</strong>
          <span>{task.detail}</span>
        </div>
        <em>{waitingForModel ? 'идёт…' : `${rawPercent}%`}</em>
      </div>
      <div className="progressTrack" aria-hidden="true">
        <i style={{ width: `${rawPercent}%` }} />
      </div>
      <div className="progressMeta">
        <span>{remainingText}</span>
      </div>
    </div>
  );
}

async function readableResponseError(response, fallbackMessage) {
  try {
    const payload = await response.json();
    const detail = payload?.detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (detail?.message) return detail.message;
  } catch (err) {
    // The server may return an empty or non-JSON response.
  }
  return fallbackMessage;
}

function distributionRowsFromClassCounts(classes) {
  const total = (classes || []).reduce((sum, item) => sum + Number(item.count || 0), 0);
  return (classes || []).map((item) => {
    const count = Number(item.count || 0);
    return {
      label: item.name,
      range: item.name,
      count,
      share: total ? count / total : 0,
    };
  });
}

function App() {
  const canvasRef = useRef(null);
  const imageRef = useRef(null);
  const manualCanvasRef = useRef(null);
  const manualMapImageRef = useRef(null);
  const maskEditorCanvasRef = useRef(null);
  const maskEditorLayerRef = useRef(null);
  const maskEditorImageRef = useRef(null);
  const maskEditorSourceImageRef = useRef(null);
  const maskEditorDrawingRef = useRef(null);
  const previewObjectUrlRef = useRef(null);
  const uploadPreviewObjectUrlsRef = useRef([]);
  const videoObjectUrlRef = useRef(null);
  const videoPlayerRef = useRef(null);
  const progressClearRef = useRef(null);
  const pendingStageKeyRef = useRef(null);

  const [showUploadDialog, setShowUploadDialog] = useState(false);
  const [showSettingsDialog, setShowSettingsDialog] = useState(false);
  const [showFragmentsDialog, setShowFragmentsDialog] = useState(false);
  const [showManualEditor, setShowManualEditor] = useState(false);
  const [showMaskEditor, setShowMaskEditor] = useState(false);
  const [maskEditorTarget, setMaskEditorTarget] = useState(null);
  const [maskEditorTool, setMaskEditorTool] = useState('draw');
  const [maskEditorMode, setMaskEditorMode] = useState('free');
  const [maskEditorWidth, setMaskEditorWidth] = useState('3');
  const [maskEditorStrokes, setMaskEditorStrokes] = useState([]);
  const [maskEditorRedo, setMaskEditorRedo] = useState([]);
  const [maskEditorSourceIndex, setMaskEditorSourceIndex] = useState(0);
  const [maskEditorOverlayEnabled, setMaskEditorOverlayEnabled] = useState(true);
  const [maskEditorOverlayOpacity, setMaskEditorOverlayOpacity] = useState('0.85');
  const [showOriginalPreview, setShowOriginalPreview] = useState(false);
  const [page, setPage] = useState('analysis');
  const [dashboard, setDashboard] = useState(null);
  const [selectedDashboardDepositId, setSelectedDashboardDepositId] = useState('');
  const [deposits, setDeposits] = useState([]);
  const [depositName, setDepositName] = useState('');
  const [manualSelection, setManualSelection] = useState([]);
  const [manualSourceIndex, setManualSourceIndex] = useState(0);
  const [stageSourceIndex, setStageSourceIndex] = useState(0);
  const [uploadPreviewItems, setUploadPreviewItems] = useState([]);
  const [uploadPreviewIndex, setUploadPreviewIndex] = useState(0);
  const [showCompletionDialog, setShowCompletionDialog] = useState(false);
  const [showCrackDialog, setShowCrackDialog] = useState(false);
  const [imagesPerRow, setImagesPerRow] = useState(3);
  const [removeCracksEnabled, setRemoveCracksEnabled] = useState(true);
  const [completionSettings, setCompletionSettings] = useState({
    directionalLength: '19',
    endpointBridgeDistance: '45',
    softCloseMaxSize: '25',
    thicknessPx: '2',
    strongThreshold: '0.70',
    weakThreshold: '0.30',
    maxPathStretch: '2.0',
    maxGapDistance: '64',
    turnPenalty: '0.35',
  });
  const [grainGraphSettings, setGrainGraphSettings] = useState({
    mergeThreshold: '0.48',
    seedSpacingPx: '24',
    boundaryThreshold: '0.50',
  });
  const [thinningSettings, setThinningSettings] = useState({
    method: 'zhang_suen',
    thicknessPx: '1',
    cleanupMinArea: '12',
  });
  const [pruneSettings, setPruneSettings] = useState({
    maxBranchLength: '10000',
    thicknessPx: '2',
  });
  const [crackSettings, setCrackSettings] = useState({
    colorThreshold: '5',
    majority: '0.90',
  });
  const [qualitySettings, setQualitySettings] = useState({
    minBoundaryDensityPct: '0.15',
    maxBoundaryDensityPct: '24',
    maxStepChangePct: '18',
    maxEndpointsPerMp: '2500',
    minGrainCount: '5',
  });
  const [dataMode, setDataMode] = useState('single');
  const [singleFile, setSingleFile] = useState(null);
  const [multiFiles, setMultiFiles] = useState([]);
  const [hasSampleRotation, setHasSampleRotation] = useState(false);
  const [multiAngleStepDeg, setMultiAngleStepDeg] = useState('10');
  const [videoFile, setVideoFile] = useState(null);
  const [videoFrameCount, setVideoFrameCount] = useState('7');
  const [videoPreviewUrl, setVideoPreviewUrl] = useState('');
  const [alignmentStrategy, setAlignmentStrategy] = useState('union_tiles_with_valid_masks');
  const [segmentationStrategy, setSegmentationStrategy] = useState('auto');
  const [segmentationSensitivity, setSegmentationSensitivity] = useState('0.50');

  const [probabilitySensitivity, setProbabilitySensitivity] = useState(0.50);
  const [imageUrl, setImageUrl] = useState('');
  const [line, setLine] = useState(null);
  const [draftStart, setDraftStart] = useState(null);
  const [draftEnd, setDraftEnd] = useState(null);
  const [microns, setMicrons] = useState('100');
  const [minGrainSizeUm, setMinGrainSizeUm] = useState('0');
  const [busy, setBusy] = useState(false);
  const [progressTask, setProgressTask] = useState(null);
  const [progressTick, setProgressTick] = useState(0);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyIndex, setHistoryIndex] = useState(-1);
  const [resultVersion, setResultVersion] = useState(0);
  const [selectedVariantId, setSelectedVariantId] = useState('');
  const [selectedGrain, setSelectedGrain] = useState(null);
  const [error, setError] = useState('');
  const [activeStageKey, setActiveStageKey] = useState('calibration');
  const [savedAnalyses, setSavedAnalyses] = useState([]);
  const [savedAnalysesLoading, setSavedAnalysesLoading] = useState(false);
  const [historySearch, setHistorySearch] = useState('');
  const [historyDateFrom, setHistoryDateFrom] = useState('');
  const [historyDateTo, setHistoryDateTo] = useState('');
  const [depositSearch, setDepositSearch] = useState('');
  const [selectedDepositNames, setSelectedDepositNames] = useState([]);
  const [modelsPanel, setModelsPanel] = useState({ models: [], training_jobs: [], queue: null, diagnostics: null });
  const [modelsLoading, setModelsLoading] = useState(false);
  const [trainingSubmitting, setTrainingSubmitting] = useState(false);
  const [trainingParams, setTrainingParams] = useState({
    modelId: '',
    epochs: '8',
    batchSize: '2',
    learningRate: '0.0001',
    freezeEncoder: true,
    dryRun: true,
  });

  const lineLength = useMemo(() => {
    if (!line) return 0;
    return Math.hypot(line.x2 - line.x1, line.y2 - line.y1);
  }, [line]);

  const selectedDataLabel = useMemo(() => {
    if (dataMode === 'single' && singleFile) return singleFile.name;
    if (dataMode === 'multi' && multiFiles.length) return `${multiFiles.length} фото`;
    if (dataMode === 'video' && videoFile) return videoFile.name;
    return 'данные не загружены';
  }, [dataMode, singleFile, multiFiles, videoFile]);

  const activeVariant = useMemo(() => {
    if (!result?.variants?.length) return result;
    return result.variants.find((variant) => variant.variant_id === selectedVariantId) || result.variants[0];
  }, [result, selectedVariantId]);

  const activeResult = useMemo(() => {
    if (!result) return null;
    return activeVariant ? { ...result, ...activeVariant } : result;
  }, [result, activeVariant]);
  const operationHistory = useMemo(() => {
    const saved = activeResult?.operation_history || activeResult?.postprocess_settings?.steps || [];
    return Array.isArray(saved) ? saved : [];
  }, [activeResult?.operation_history, activeResult?.postprocess_settings]);


  const grainsByColor = useMemo(() => {
    const map = new Map();
    activeResult?.grains?.forEach((grain) => {
      if (Array.isArray(grain.map_color_rgb)) {
        map.set(grain.map_color_rgb.join(','), grain);
      }
    });
    return map;
  }, [activeResult]);

  const frameExports = activeResult?.alignment?.video_frame_exports;
  const manualSourceImages = useMemo(() => {
    const urls = activeResult?.prepared_image_urls || [];
    const aligned = urls.filter((url) => /aligned_common_\d+/i.test(url));
    const sources = aligned.length ? aligned : urls.filter((url) => /source_resized_\d+/i.test(url));
    const fallback = activeResult?.prepared_image_url ? [activeResult.prepared_image_url] : [];
    return (sources.length ? sources : fallback).map((url, index, list) => ({
      url,
      index,
      total: list.length,
      label: `${index + 1} / ${list.length}`,
    }));
  }, [activeResult?.prepared_image_url, activeResult?.prepared_image_urls]);
  const manualSourceImage = manualSourceImages[Math.min(manualSourceIndex, Math.max(0, manualSourceImages.length - 1))] || null;
  const stageSourceImage = manualSourceImages[Math.min(stageSourceIndex, Math.max(0, manualSourceImages.length - 1))] || null;
  const maskEditorSourceImage = manualSourceImages[Math.min(maskEditorSourceIndex, Math.max(0, manualSourceImages.length - 1))] || null;
  const uploadPreviewItem = uploadPreviewItems[Math.min(uploadPreviewIndex, Math.max(0, uploadPreviewItems.length - 1))] || null;
  const currentMaskEditorTarget = useMemo(() => {
    const maskUrl = activeResult?.mask_url || activeResult?.current_mask_url || activeResult?.raw_mask_url;
    if (!maskUrl) return null;
    return {
      label: activeResult?.operation_label || 'Текущая маска',
      maskUrl,
      historyPosition: Math.max(0, historyIndex),
    };
  }, [activeResult?.current_mask_url, activeResult?.mask_url, activeResult?.operation_label, activeResult?.raw_mask_url, historyIndex]);
  const selectedDashboardDeposit = useMemo(() => {
    const rows = dashboard?.deposits || [];
    if (!rows.length) return null;
    return rows.find((item) => String(item.id) === String(selectedDashboardDepositId)) || rows[0];
  }, [dashboard, selectedDashboardDepositId]);
  const modelRows = modelsPanel.models || [];
  const trainingJobs = modelsPanel.training_jobs || [];
  const modelDiagnostics = modelsPanel.diagnostics || {};
  const activeModelRows = useMemo(() => modelRows.filter((model) => model.status === 'active'), [modelRows]);
  const dashboardClassesForChart = selectedDashboardDeposit?.classes || dashboard?.classes || [];
  const dashboardClassDistributionRows = useMemo(() => distributionRowsFromClassCounts(dashboardClassesForChart), [dashboardClassesForChart]);
  const canStepBack = historyIndex > 0;
  const canStepForward = historyIndex >= 0 && historyIndex < history.length - 1;
  const visibleSteps = useMemo(() => {
    if (historyIndex < 0) return [];
    return history.slice(0, historyIndex + 1);
  }, [history, historyIndex]);

  const historyDeposits = useMemo(() => {
    const names = new Set(savedAnalyses.map((item) => item.deposit).filter(Boolean));
    return Array.from(names).sort((a, b) => a.localeCompare(b, 'ru'));
  }, [savedAnalyses]);

  const visibleHistoryDeposits = useMemo(() => {
    const query = normalizedText(depositSearch);
    if (!query) return historyDeposits;
    return historyDeposits.filter((name) => normalizedText(name).includes(query));
  }, [depositSearch, historyDeposits]);

  const filteredSavedAnalyses = useMemo(() => {
    const query = normalizedText(historySearch);
    const selected = new Set(selectedDepositNames.map(normalizedText));
    const fromDate = historyDateFrom ? new Date(`${historyDateFrom}T00:00:00`) : null;
    const toDate = historyDateTo ? new Date(`${historyDateTo}T23:59:59.999`) : null;

    return savedAnalyses.filter((item) => {
      const createdAt = item.created_at ? new Date(item.created_at) : null;
      if (fromDate && (!createdAt || createdAt < fromDate)) return false;
      if (toDate && (!createdAt || createdAt > toDate)) return false;
      if (selected.size && !selected.has(normalizedText(item.deposit))) return false;
      if (!query) return true;

      return [
        item.deposit,
        item.source_name,
        item.run_id,
        item.status,
        statusLabel(item.status, item.calculated),
      ].some((value) => normalizedText(value).includes(query));
    });
  }, [historyDateFrom, historyDateTo, historySearch, savedAnalyses, selectedDepositNames]);

  const outputStages = useMemo(() => {
    const stages = [];
    const initialQualityResult = visibleSteps[0] || activeResult;

    if (imageUrl) {
      stages.push({
        key: 'calibration',
        kind: 'calibration',
        label: 'Калибровка масштаба',
        description: 'Исходный кадр для контрольного отрезка: по нему система переводит пиксели в микрометры.',
      });
    }

    if (activeResult?.prepared_image_url) {
      stages.push({
        key: 'prepared',
        url: activeResult.prepared_image_url,
        alt: 'Подготовленный фрагмент',
        label: 'Подготовленный фрагмент',
        description: frameExports?.prepared_fragment_urls?.length
          ? 'Общая область после выравнивания кадров. Нажмите на изображение, чтобы открыть фрагменты видео.'
          : 'Изображение, приведенное к внутреннему формату перед сегментацией.',
        onClick: frameExports?.prepared_fragment_urls?.length ? () => setShowFragmentsDialog(true) : undefined,
      });
    }

    if (activeResult?.probability_url) {
      stages.push({
        key: 'ecpn-probability',
        kind: 'probability',
        url: activeResult.probability_url,
        probabilityUrl: activeResult.probability_url,
        agreementUrl: activeResult.agreement_url,
        agreementStats: activeResult.agreement_stats,
        alt: 'Сила ответа ECPN',
        label: 'Сила ответа ECPN',
        description: 'Полная карта ответа модели от 0 до 1. Чем выше чувствительность, тем больше слабых границ сохраняется; модель повторно не запускается.',
        qualityControl: initialQualityResult?.quality_control,
        legacyConfidence: initialQualityResult?.confidence,
      });
    }

    if (activeResult?.raw_mask_url) {
      stages.push({
        key: 'raw-mask',
        url: activeResult.raw_mask_url,
        alt: 'Первичная маска',
        label: 'Первичная маска ECPN',
        description: 'Черновая маска границ, полученная моделью до предметной постобработки.',
        qualityControl: initialQualityResult?.quality_control,
        legacyConfidence: initialQualityResult?.confidence,
        maskUrl: activeResult.raw_mask_url,
        historyPosition: 0,
        editable: Boolean(activeResult.raw_mask_url),
      });
    }

    visibleSteps.forEach((step, index) => {
      const imageUrlForStep = step.highlight_url || step.grain_map_url || step.mask_url;
      if (!imageUrlForStep) return;
      const isCurrent = index === historyIndex;
      stages.push({
        key: historyStageKey(step, index),
        url: imageUrlForStep,
        alt: step.grain_map_url ? 'Карта зерен' : 'Маска шага',
        label: `${index + 1}. ${step.operation_label || step.variant_label || 'Шаг обработки'}`,
        description: describeStage(step.operation, isCurrent),
        qualityControl: step.quality_control,
        legacyConfidence: step.confidence,
        current: isCurrent,
        crossOrigin: (step.grain_map_url || step.highlight_url) ? 'anonymous' : undefined,
        selectableGrain: Boolean(step.grain_map_url && isCurrent),
        maskUrl: step.mask_url,
        historyPosition: index,
        editable: Boolean(step.mask_url),
      });
    });

    if (activeResult?.mask_url) {
      stages.push({
        key: 'final-mask',
        url: activeResult.mask_url,
        alt: 'Итоговая маска',
        label: 'Итоговая маска',
        description: 'Текущая очищенная маска, по которой выполняется выделение зерен и расчет характеристик.',
        qualityControl: activeResult.quality_control,
        legacyConfidence: activeResult.confidence,
        maskUrl: activeResult.mask_url,
        historyPosition: historyIndex,
        editable: Boolean(activeResult.mask_url),
      });
    }

    if (activeResult?.grain_map_url) {
      stages.push({
        key: 'grain-map',
        url: activeResult.grain_map_url,
        alt: 'Карта зерен',
        label: 'Карта зерен',
        description: 'Цветная карта отдельных зерен. Нажмите на зерно, чтобы увидеть его параметры справа.',
        qualityControl: activeResult.quality_control,
        legacyConfidence: activeResult.confidence,
        crossOrigin: 'anonymous',
        selectableGrain: true,
        maskUrl: activeResult.mask_url,
        historyPosition: historyIndex,
        editable: Boolean(activeResult.mask_url),
      });
    }

    if (activeResult?.overlay_url) {
      stages.push({
        key: 'overlay',
        url: activeResult.overlay_url,
        alt: 'Наложение маски',
        label: 'Наложение маски',
        description: 'Проверочный слой: показывает, как текущая маска ложится на подготовленное изображение.',
        qualityControl: activeResult.quality_control,
        legacyConfidence: activeResult.confidence,
        maskUrl: activeResult.mask_url,
        historyPosition: historyIndex,
        editable: Boolean(activeResult.mask_url),
      });
    }

    if (activeResult?.small_filled_raw_mask_url) {
      stages.push({
        key: 'small-filtered-mask',
        url: activeResult.small_filled_raw_mask_url,
        alt: 'Маска после фильтрации малых областей',
        label: 'Фильтрация малых областей',
        description: 'Дополнительная проверка областей, которые были исключены как слишком малые для анализа.',
        qualityControl: activeResult.quality_control,
        legacyConfidence: activeResult.confidence,
        maskUrl: activeResult.small_filled_raw_mask_url,
        historyPosition: historyIndex,
        editable: Boolean(activeResult.small_filled_raw_mask_url),
      });
    }

    return stages;
  }, [activeResult, frameExports, historyIndex, imageUrl, visibleSteps]);

  const activeStage = useMemo(() => (
    outputStages.find((stage) => stage.key === activeStageKey) || outputStages.find((stage) => stage.current) || outputStages[0] || null
  ), [activeStageKey, outputStages]);

  useEffect(() => {
    const savedThreshold = Number(activeResult?.ecpn_threshold);
    if (Number.isFinite(savedThreshold) && savedThreshold >= 0.05 && savedThreshold <= 0.95) {
      setProbabilitySensitivity(Number((1 - savedThreshold).toFixed(2)));
    } else {
      setProbabilitySensitivity(0.5);
    }
  }, [activeResult?.id, activeResult?.ecpn_threshold]);

  useEffect(() => {
    if (!progressTask || progressTask.done) return undefined;
    const intervalId = window.setInterval(() => {
      setProgressTick((tick) => tick + 1);
    }, 300);
    return () => window.clearInterval(intervalId);
  }, [progressTask?.startedAt, progressTask?.done]);

  useEffect(() => {
    if (!outputStages.length) return;
    const pendingStageKey = pendingStageKeyRef.current;
    if (pendingStageKey && outputStages.some((stage) => stage.key === pendingStageKey)) {
      pendingStageKeyRef.current = null;
      setActiveStageKey(pendingStageKey);
      return;
    }
    const hasSelectedStage = outputStages.some((stage) => stage.key === activeStageKey);
    if (!hasSelectedStage && !pendingStageKey) {
      setActiveStageKey(outputStages.find((stage) => stage.current)?.key || outputStages[0].key);
    }
  }, [activeStageKey, outputStages]);

  useEffect(() => {
    fetch(`${API_URL}/deposits`).then((response) => response.ok ? response.json() : []).then(setDeposits).catch(() => {});
  }, []);

  useEffect(() => {
    if (page !== 'dashboard') return;
    fetch(`${API_URL}/dashboard`).then((response) => response.json()).then(setDashboard).catch((err) => setError(err.message));
  }, [page, resultVersion]);

  useEffect(() => {
    if (page !== 'models') return undefined;
    loadModelsPanel();
    const timer = window.setInterval(loadModelsPanel, 5000);
    return () => window.clearInterval(timer);
  }, [page]);

  useEffect(() => {
    if (!modelRows.length || trainingParams.modelId) return;
    const active = modelRows.find((model) => model.status === 'active') || modelRows[0];
    setTrainingParams((current) => ({ ...current, modelId: String(active.id) }));
  }, [modelRows, trainingParams.modelId]);

  useEffect(() => {
    const rows = dashboard?.deposits || [];
    if (!rows.length) {
      if (selectedDashboardDepositId) setSelectedDashboardDepositId('');
      return;
    }
    const hasSelectedDeposit = rows.some((item) => String(item.id) === String(selectedDashboardDepositId));
    if (!hasSelectedDeposit) {
      const firstWithGrains = rows.find((item) => Number(item.grains || 0) > 0) || rows[0];
      setSelectedDashboardDepositId(String(firstWithGrains.id));
    }
  }, [dashboard, selectedDashboardDepositId]);

  useEffect(() => {
    if (page !== 'history') return;
    loadSavedAnalyses();
  }, [page, resultVersion]);

  useEffect(() => {
    drawManualCanvas();
  }, [showManualEditor, manualSelection, activeResult?.grain_map_url, resultVersion]);

  useEffect(() => {
    setManualSourceIndex(0);
  }, [showManualEditor, activeResult?.id, activeResult?.prepared_image_url]);

  useEffect(() => {
    if (manualSourceIndex >= manualSourceImages.length) {
      setManualSourceIndex(Math.max(0, manualSourceImages.length - 1));
    }
  }, [manualSourceImages.length, manualSourceIndex]);

  useEffect(() => {
    setStageSourceIndex(0);
  }, [activeResult?.id, activeResult?.prepared_image_url]);

  useEffect(() => {
    if (stageSourceIndex >= manualSourceImages.length) {
      setStageSourceIndex(Math.max(0, manualSourceImages.length - 1));
    }
  }, [manualSourceImages.length, stageSourceIndex]);

  useEffect(() => {
    if (uploadPreviewIndex >= uploadPreviewItems.length) {
      setUploadPreviewIndex(Math.max(0, uploadPreviewItems.length - 1));
    }
  }, [uploadPreviewItems.length, uploadPreviewIndex]);

  useEffect(() => {
    if (dataMode !== 'video' || !videoPreviewUrl) return;
    const controller = new AbortController();
    const { signal } = controller;
    const requestedFrames = Math.max(1, Math.min(360, Number(videoFrameCount) || 1));
    buildVideoFramePreviews(videoPreviewUrl, Math.min(requestedFrames, 24), requestedFrames, signal)
      .then((frames) => {
        if (signal.aborted) return;
        setUploadPreviewItems(frames);
        setUploadPreviewIndex(0);
      })
      .catch((err) => {
        if (!signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [videoFrameCount, dataMode, videoPreviewUrl]);

  function assetUrl(url) {
    if (!url) return '';
    if (url.startsWith('blob:') || url.startsWith('data:') || url.startsWith('http://') || url.startsWith('https://')) {
      return url;
    }
    const separator = url.includes('?') ? '&' : '?';
    return `${API_URL}${url}${separator}v=${resultVersion}`;
  }

  function startProgressTask(kind, estimatedMs) {
    const meta = PROGRESS_TASK_META[kind] || {
      label: 'Обработка',
      detail: 'Выполняется текущий этап',
    };
    if (progressClearRef.current) {
      window.clearTimeout(progressClearRef.current);
      progressClearRef.current = null;
    }
    setProgressTick(0);
    setProgressTask({
      kind,
      ...meta,
      estimatedMs: Math.max(1000, estimatedMs),
      startedAt: Date.now(),
      done: false,
    });
  }

  function finishProgressTask() {
    setProgressTask((current) => (
      current ? { ...current, done: true, finishedAt: Date.now() } : null
    ));
    if (progressClearRef.current) window.clearTimeout(progressClearRef.current);
    progressClearRef.current = window.setTimeout(() => {
      setProgressTask(null);
      progressClearRef.current = null;
    }, 650);
  }

  function estimateProcessMs() {
    if (dataMode === 'video') {
      const frames = Math.max(1, Number(videoFrameCount) || 1);
      const multiBatches = frames >= 7 ? Math.ceil((frames - 6) / 7) : 0;
      return 15000 + frames * 1000 + multiBatches * 32000;
    }
    if (dataMode === 'multi') {
      return Math.min(120000, 12000 + Math.max(1, multiFiles.length) * 5200);
    }
    return 18000;
  }

  function estimatePipelineMs(operation) {
    const segments = Number(activeResult?.metrics?.segments || activeResult?.grain_summary?.grains || 0);
    const sizeCost = Math.min(26000, segments * 6);
    const baseByOperation = {
      complete: 30000,
      threshold_ecpn: 6000,
      grain_map: 35000,
      one_click: 55000,
      prune: 12000,
      remove_cracks: 18000,
      calculate: 22000,
    };
    return (baseByOperation[operation] || 16000) + sizeCost;
  }

  function estimateReprocessMs() {
    return Math.min(120000, 18000 + Math.max(1, result?.variants?.length || 1) * 8000);
  }

  function stepManualSource(delta) {
    if (manualSourceImages.length < 2) return;
    setManualSourceIndex((current) => (
      (current + delta + manualSourceImages.length) % manualSourceImages.length
    ));
  }

  function stepMaskEditorSource(delta) {
    if (manualSourceImages.length < 2) return;
    setMaskEditorOverlayEnabled(true);
    setMaskEditorSourceIndex((current) => (
      (current + delta + manualSourceImages.length) % manualSourceImages.length
    ));
  }

  function stepStageSource(delta) {
    if (manualSourceImages.length < 2) return;
    setStageSourceIndex((current) => (
      (current + delta + manualSourceImages.length) % manualSourceImages.length
    ));
  }

  function stepUploadPreview(delta) {
    if (uploadPreviewItems.length < 2) return;
    setUploadPreviewIndex((current) => (
      (current + delta + uploadPreviewItems.length) % uploadPreviewItems.length
    ));
  }

  function useUploadPreviewForCalibration() {
    if (dataMode === 'multi' && multiFiles[uploadPreviewIndex]) {
      setImagePreviewFromFile(multiFiles[uploadPreviewIndex], true);
      setDataMode('multi');
      return;
    }
    if (dataMode === 'video' && uploadPreviewItem?.url) {
      setImageUrl(uploadPreviewItem.url);
      setLine(null);
      setResult(null);
      setHistory([]);
      setHistoryIndex(-1);
      setSelectedGrain(null);
      setActiveStageKey('calibration');
      setDataMode('video');
      setError('');
    }
  }

  function commitResult(nextResult, resetHistory = false, historyBase = null) {
    const next = appendHistoryStep(history, historyIndex, nextResult, { resetHistory, historyBase });
    setResult(nextResult);
    setHistory(next);
    setHistoryIndex(next.length - 1);
    setResultVersion((version) => version + 1);
  }

  function restoreSavedHistory(savedResult) {
    const entries = Array.isArray(savedResult?.operation_history)
      ? savedResult.operation_history.filter((entry) => entry?.step_id)
      : [];
    if (!entries.length) return [savedResult];

    const byId = new Map(entries.map((entry) => [entry.step_id, entry]));
    const currentMaskUrl = savedResult.current_mask_url || savedResult.mask_url;
    let cursor = [...entries].reverse().find((entry) => entry.output_mask_url === currentMaskUrl) || entries[entries.length - 1];
    const lineage = [];
    const visited = new Set();
    while (cursor && !visited.has(cursor.step_id)) {
      visited.add(cursor.step_id);
      lineage.push(cursor);
      cursor = cursor.parent_step_id ? byId.get(cursor.parent_step_id) : null;
    }
    lineage.reverse();

    return lineage.map((entry, index) => {
      const artifacts = entry.artifact_urls || {};
      const isCurrent = index === lineage.length - 1;
      return {
        ...savedResult,
        ...artifacts,
        step_id: entry.step_id,
        operation: entry.operation || 'ecpn',
        status: entry.operation || savedResult.status,
        operation_label: entry.label || entry.operation || 'Шаг обработки',
        variant_id: entry.step_id,
        variant_label: entry.label || entry.operation || 'Шаг обработки',
        mask_url: entry.output_mask_url || artifacts.mask_url || savedResult.raw_mask_url,
        overlay_url: artifacts.overlay_url || null,
        highlight_url: artifacts.highlight_url || null,
        grain_map_url: artifacts.grain_map_url || null,
        grain_labels_url: artifacts.grain_labels_url || null,
        calculated: Boolean(entry.calculated),
        applied_settings: entry.settings || {},
        step_stats: entry.stats || {},
        confidence: entry.confidence || {},
        quality_control: entry.quality_control || {},
        grains: isCurrent && entry.calculated ? (savedResult.grains || []) : [],
        grain_summary: isCurrent && entry.calculated ? (savedResult.grain_summary || {}) : {},
        classification: isCurrent && entry.calculated ? (savedResult.classification || []) : [],
      };
    });
  }

  function navigateHistory(delta) {
    const target = historyNavigationTarget(history, historyIndex, delta);
    if (!target) return;
    const nextStageKey = historyStageKey(target.result, target.index);
    pendingStageKeyRef.current = null;
    setHistoryIndex(target.index);
    setResult(target.result);
    setSelectedVariantId('');
    setSelectedGrain(null);
    setActiveStageKey(nextStageKey);
    setResultVersion((version) => version + 1);
  }

  function stepBack() {
    if (canStepBack) navigateHistory(-1);
  }

  function stepForward() {
    if (canStepForward) navigateHistory(1);
  }

  useEffect(() => {
    drawCanvas();
  }, [imageUrl, line, draftStart, draftEnd, activeStageKey]);

  useEffect(() => {
    return () => {
      if (progressClearRef.current) window.clearTimeout(progressClearRef.current);
      clearPreviousPreviewUrl();
      clearUploadPreviewUrls();
      revokeVideoObjectUrl();
    };
  }, []);

  function clearPreviousPreviewUrl() {
    if (previewObjectUrlRef.current) {
      URL.revokeObjectURL(previewObjectUrlRef.current);
      previewObjectUrlRef.current = null;
    }
  }

  function clearUploadPreviewUrls() {
    uploadPreviewObjectUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    uploadPreviewObjectUrlsRef.current = [];
    setUploadPreviewItems([]);
    setUploadPreviewIndex(0);
  }

  function revokeVideoObjectUrl() {
    if (videoObjectUrlRef.current) {
      URL.revokeObjectURL(videoObjectUrlRef.current);
      videoObjectUrlRef.current = null;
    }
  }

  function clearPreviousVideoUrl() {
    revokeVideoObjectUrl();
    setVideoPreviewUrl('');
  }

  function setImagePreviewFromFile(file, keepUploadPreview = false) {
    clearPreviousPreviewUrl();
    clearPreviousVideoUrl();
    if (!keepUploadPreview) clearUploadPreviewUrls();
    const url = URL.createObjectURL(file);
    previewObjectUrlRef.current = url;
    setImageUrl(url);
    setLine(null);
    setResult(null);
    setHistory([]);
    setHistoryIndex(-1);
    setSelectedGrain(null);
    setActiveStageKey('calibration');
  }

  function setUploadPreviewFromFiles(files) {
    clearUploadPreviewUrls();
    const items = files.map((file, index) => {
      const url = URL.createObjectURL(file);
      uploadPreviewObjectUrlsRef.current.push(url);
      return {
        url,
        index,
        total: files.length,
        label: `${index + 1} / ${files.length}`,
        title: file.name || `Изображение ${index + 1}`,
      };
    });
    setUploadPreviewItems(items);
    setUploadPreviewIndex(0);
  }

  async function setVideoPreviewFromFile(file) {
    clearPreviousPreviewUrl();
    clearPreviousVideoUrl();
    clearUploadPreviewUrls();
    const url = URL.createObjectURL(file);
    videoObjectUrlRef.current = url;
    setVideoPreviewUrl(url);

    const video = document.createElement('video');
    video.muted = true;
    video.preload = 'auto';
    const loaded = waitForMediaEvent(video, 'loadeddata');
    video.src = url;

    try {
      await loaded;
      if (videoObjectUrlRef.current === url) setImagePreviewFromVideo(video);
    } catch (err) {
      if (videoObjectUrlRef.current === url) throw err;
    } finally {
      video.removeAttribute('src');
      video.load();
    }
  }

  async function buildVideoFramePreviews(videoUrl, frameCount, requestedFrameCount, signal) {
    const video = document.createElement('video');
    video.muted = true;
    video.preload = 'auto';
    const loaded = waitForMediaEvent(video, 'loadedmetadata', signal);
    video.src = videoUrl;

    try {
      await loaded;
      const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      const frames = [];

      for (let index = 0; index < frameCount; index += 1) {
        const time = frameCount === 1 ? 0 : (duration * index) / (frameCount - 1);
        await seekVideo(video, time, signal);
        signal.throwIfAborted();
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        frames.push({
          url: canvas.toDataURL('image/png'),
          index,
          total: frameCount,
          label: requestedFrameCount > frameCount
            ? `Предпросмотр ${index + 1} / ${frameCount} · ECPN обработает ${requestedFrameCount}`
            : `${index + 1} / ${frameCount}`,
          title: `Предпросмотр кадра ${index + 1}`,
        });
      }
      return frames;
    } finally {
      video.removeAttribute('src');
      video.load();
    }
  }

  function waitForMediaEvent(element, eventName, signal) {
    if (signal?.aborted) return Promise.reject(signal.reason);
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        element.removeEventListener(eventName, onReady);
        element.removeEventListener('error', onError);
        signal?.removeEventListener('abort', onAbort);
      };
      const onReady = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error('Не удалось подготовить предпросмотр видео'));
      };
      const onAbort = () => {
        cleanup();
        reject(signal.reason);
      };
      element.addEventListener(eventName, onReady, { once: true });
      element.addEventListener('error', onError, { once: true });
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }

  async function seekVideo(video, time, signal) {
    signal.throwIfAborted();
    if (Math.abs((video.currentTime || 0) - time) < 0.04) {
      if (video.readyState >= 2) return;
      await waitForMediaEvent(video, 'loadeddata', signal);
      return;
    }
    const seeked = waitForMediaEvent(video, 'seeked', signal);
    video.currentTime = time;
    await seeked;
  }

  function setImagePreviewFromVideo(video) {
    if (!video?.videoWidth || !video?.videoHeight) return false;

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    setImageUrl(canvas.toDataURL('image/png'));
    setLine(null);
    setResult(null);
    setHistory([]);
    setHistoryIndex(-1);
    setSelectedGrain(null);
    return true;
  }

  function captureVideoFrameForCalibration() {
    const ok = setImagePreviewFromVideo(videoPlayerRef.current);
    if (!ok) {
      setError('Дождитесь загрузки кадра видео, затем попробуйте ещё раз.');
      return;
    }
    setDataMode('video');
    setError('');
  }

  function drawCanvas() {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    if (!canvas || !img || !imageUrl) return;

    const ctx = canvas.getContext('2d');
    const maxWidth = canvas.closest('.canvasWrap')?.clientWidth || canvas.parentElement.clientWidth;
    const scale = maxWidth / img.naturalWidth;
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    const activeLine = line || (draftStart && draftEnd
      ? { x1: draftStart.x, y1: draftStart.y, x2: draftEnd.x, y2: draftEnd.y }
      : null);

    if (activeLine) {
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      ctx.strokeStyle = '#ff2d00';
      ctx.shadowColor = 'rgba(255, 255, 255, 0.9)';
      ctx.shadowBlur = 4;
      ctx.beginPath();
      ctx.moveTo(activeLine.x1 * scale, activeLine.y1 * scale);
      ctx.lineTo(activeLine.x2 * scale, activeLine.y2 * scale);
      ctx.stroke();
      ctx.shadowBlur = 0;

      [activeLine.x1, activeLine.x2].forEach((x, i) => {
        const y = i === 0 ? activeLine.y1 : activeLine.y2;
        const radius = i === 0 ? 4 : 3.5;
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(x * scale, y * scale, radius + 2, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = i === 0 ? '#ff2d00' : '#ffd400';
        ctx.beginPath();
        ctx.arc(x * scale, y * scale, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#111827';
        ctx.stroke();
      });
    }
  }

  function canvasPoint(event) {
    const canvas = canvasRef.current;
    const img = imageRef.current;
    const rect = canvas.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left) * img.naturalWidth / rect.width,
      y: (event.clientY - rect.top) * img.naturalHeight / rect.height,
    };
  }

  function onCanvasDown(event) {
    if (!imageUrl || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = canvasPoint(event);
    setLine(null);
    setDraftStart(point);
    setDraftEnd(point);
  }

  function onCanvasMove(event) {
    if (!draftStart) return;
    setDraftEnd(canvasPoint(event));
  }

  function onCanvasUp(event) {
    if (!draftStart) return;
    const end = draftEnd || canvasPoint(event);
    setLine({ x1: draftStart.x, y1: draftStart.y, x2: end.x, y2: end.y });
    setDraftStart(null);
    setDraftEnd(null);
  }

  function hasData() {
    if (dataMode === 'single') return Boolean(singleFile);
    if (dataMode === 'multi') return multiFiles.length > 0;
    return Boolean(videoFile);
  }

  async function process() {
    if (!hasData() || !depositName.trim() || !line || Number(microns) <= 0 || Number(minGrainSizeUm) < 0) {
      setError('Загрузите данные, укажите месторождение, нарисуйте линию и задайте корректные размеры.');
      return;
    }
    if (dataMode === 'video' && (Number(videoFrameCount) < 1 || Number(videoFrameCount) > 360)) {
      setError('Для видео выберите от 1 до 360 кадров ECPN. Промежуточные кадры для совмещения программа использует автоматически.');
      return;
    }

    setBusy(true);
    startProgressTask('process', estimateProcessMs());
    setError('');
    setResult(null);
    setHistory([]);
    setHistoryIndex(-1);
    setSelectedVariantId('');
    setSelectedGrain(null);

    const body = new FormData();
    if (dataMode === 'single') {
      body.append('image', singleFile, singleFile.name);
    } else if (dataMode === 'multi') {
      multiFiles.forEach((file) => body.append('images', file, file.name));
    } else {
      body.append('video', videoFile, videoFile.name);
    }

    body.append('calibration', JSON.stringify({
      mode: dataMode,
      depositName: depositName.trim(),
      line,
      microns: Number(microns),
      minGrainSizeUm: Number(minGrainSizeUm),
      removeCracks: removeCracksEnabled,
      completionOptions: completionOptionsForPipeline(),
      probabilityOptions: probabilityOptionsForPipeline(),
      grainGraphOptions: grainGraphOptionsForPipeline(),
      pruneOptions: {
        maxBranchLength: Number(pruneSettings.maxBranchLength),
        thicknessPx: Number(pruneSettings.thicknessPx),
      },
      crackOptions: {
        colorThreshold: Number(crackSettings.colorThreshold),
        majority: Number(crackSettings.majority),
      },
      qualityOptions: qualityOptionsForPipeline(),
      hasSampleRotation: dataMode === 'video' ? false : hasSampleRotation,
      angleStepDeg: dataMode === 'video' ? 0 : Number(multiAngleStepDeg),
      videoFrameCount: Number(videoFrameCount),
      alignmentStrategy,
      segmentationStrategy,
      segmentationSensitivity: Number(segmentationSensitivity),
    }));

    try {
      const response = await fetch(`${API_URL}/process`, { method: 'POST', body });
      if (!response.ok) {
        throw new Error(await readableResponseError(
          response,
          'Не удалось выполнить анализ. Проверьте файл нейросетевой модели ECPN и повторите запуск.',
        ));
      }
      const data = await response.json();
      commitResult(data, true);
      setSelectedVariantId(data.default_variant_id || data.variants?.[0]?.variant_id || '');
      setResultVersion((version) => version + 1);
      fetch(`${API_URL}/deposits`).then((depositsResponse) => depositsResponse.ok ? depositsResponse.json() : deposits).then(setDeposits).catch(() => {});
    } catch (err) {
      setError(err.message);
    } finally {
      finishProgressTask();
      setBusy(false);
    }
  }


  function openMaskEditor(stage) {
    if (!stage?.maskUrl) return;
    maskEditorLayerRef.current = document.createElement('canvas');
    maskEditorDrawingRef.current = null;
    setMaskEditorTarget(stage);
    setMaskEditorStrokes([]);
    setMaskEditorRedo([]);
    setMaskEditorSourceIndex(0);
    setMaskEditorOverlayEnabled(true);
    setMaskEditorTool('draw');
    setMaskEditorMode('free');
    setShowMaskEditor(true);
  }

  function maskEditorPoint(event) {
    const canvas = maskEditorCanvasRef.current;
    if (!canvas || !maskEditorImageRef.current?.naturalWidth) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return [
      Math.max(0, Math.min(canvas.width - 1, (event.clientX - rect.left) * canvas.width / rect.width)),
      Math.max(0, Math.min(canvas.height - 1, (event.clientY - rect.top) * canvas.height / rect.height)),
    ];
  }

  function drawMaskEditor() {
    const canvas = maskEditorCanvasRef.current;
    const maskImage = maskEditorImageRef.current;
    const maskLayer = maskEditorLayerRef.current;
    if (!canvas || !maskLayer || !maskImage?.naturalWidth || !showMaskEditor) return;

    if (canvas.width !== maskImage.naturalWidth) canvas.width = maskImage.naturalWidth;
    if (canvas.height !== maskImage.naturalHeight) canvas.height = maskImage.naturalHeight;
    if (maskLayer.width !== canvas.width) maskLayer.width = canvas.width;
    if (maskLayer.height !== canvas.height) maskLayer.height = canvas.height;
    const maskCtx = maskLayer.getContext('2d');
    maskCtx.imageSmoothingEnabled = false;
    maskCtx.clearRect(0, 0, canvas.width, canvas.height);
    maskCtx.drawImage(maskImage, 0, 0, canvas.width, canvas.height);

    [...maskEditorStrokes, ...(maskEditorDrawingRef.current ? [maskEditorDrawingRef.current] : [])].forEach((stroke) => {
      if (!stroke.points.length) return;
      maskCtx.strokeStyle = stroke.tool === 'draw' ? '#ffffff' : '#000000';
      maskCtx.fillStyle = maskCtx.strokeStyle;
      maskCtx.lineWidth = stroke.widthPx;
      maskCtx.lineCap = 'round';
      maskCtx.lineJoin = 'round';
      if (stroke.points.length === 1) {
        maskCtx.beginPath();
        maskCtx.arc(stroke.points[0][0], stroke.points[0][1], Math.max(0.5, stroke.widthPx / 2), 0, Math.PI * 2);
        maskCtx.fill();
      } else {
        maskCtx.beginPath();
        maskCtx.moveTo(stroke.points[0][0], stroke.points[0][1]);
        stroke.points.slice(1).forEach((point) => maskCtx.lineTo(point[0], point[1]));
        maskCtx.stroke();
      }
    });

    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const sourceImage = maskEditorSourceImageRef.current;
    if (maskEditorOverlayEnabled && sourceImage?.naturalWidth) {
      ctx.drawImage(sourceImage, 0, 0, canvas.width, canvas.height);
      ctx.save();
      ctx.globalAlpha = Math.max(0.2, Math.min(1, Number(maskEditorOverlayOpacity) || 0.85));
      ctx.globalCompositeOperation = 'screen';
      ctx.drawImage(maskLayer, 0, 0);
      ctx.restore();
    } else {
      ctx.drawImage(maskLayer, 0, 0);
    }
  }

  useEffect(() => {
    drawMaskEditor();
  }, [maskEditorOverlayEnabled, maskEditorOverlayOpacity, maskEditorSourceImage?.url, maskEditorStrokes, showMaskEditor]);

  function startMaskStroke(event) {
    if (event.button !== 0 || busy || maskEditorDrawingRef.current) return;
    const point = maskEditorPoint(event);
    if (!point) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    maskEditorDrawingRef.current = {
      tool: maskEditorTool,
      widthPx: Math.max(1, Math.min(100, Number(maskEditorWidth) || 1)),
      points: [point],
      pointerId: event.pointerId,
    };
    drawMaskEditor();
  }

  function moveMaskStroke(event) {
    const stroke = maskEditorDrawingRef.current;
    if (!stroke || stroke.pointerId !== event.pointerId) return;
    const point = maskEditorPoint(event);
    if (!point) return;
    if (maskEditorMode === 'line') stroke.points = [stroke.points[0], point];
    else stroke.points.push(point);
    drawMaskEditor();
  }

  function finishMaskStroke(event) {
    const stroke = maskEditorDrawingRef.current;
    if (!stroke || stroke.pointerId !== event.pointerId) return;
    delete stroke.pointerId;
    maskEditorDrawingRef.current = null;
    setMaskEditorStrokes((current) => [...current, stroke]);
    setMaskEditorRedo([]);
  }

  function cancelMaskStroke(event) {
    if (maskEditorDrawingRef.current?.pointerId !== event.pointerId) return;
    maskEditorDrawingRef.current = null;
    drawMaskEditor();
  }

  function undoMaskStroke() {
    if (!maskEditorStrokes.length) return;
    setMaskEditorRedo((redo) => [...redo, maskEditorStrokes.at(-1)]);
    setMaskEditorStrokes(maskEditorStrokes.slice(0, -1));
  }

  function redoMaskStroke() {
    if (!maskEditorRedo.length) return;
    setMaskEditorStrokes((strokes) => [...strokes, maskEditorRedo.at(-1)]);
    setMaskEditorRedo(maskEditorRedo.slice(0, -1));
  }

  async function saveMaskEdits() {
    if (!maskEditorTarget?.maskUrl || !maskEditorStrokes.length || !result) return;
    setBusy(true);
    setError('');
    startProgressTask('manual_edit', 10000);
    try {
      const response = await fetch(`${API_URL}/manual-mask-edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: result.id,
          currentMaskUrl: maskEditorTarget.maskUrl,
          micronsPerPixel: activeResult.metrics.microns_per_pixel,
          minGrainSizeUm: Number(minGrainSizeUm),
          strokes: maskEditorStrokes.map(({ tool, widthPx, points }) => ({ tool, widthPx, points })),
          qualityOptions: qualityOptionsForPipeline(),
        }),
      });
      if (!response.ok) {
        throw new Error(await readableResponseError(response, 'Не удалось сохранить ручную правку.'));
      }
      const data = await response.json();
      const nextResult = { ...result, ...data, segmentation_source: result.segmentation_source, alignment: { ...(result.alignment || {}), ...(data.alignment || {}) } };
      pendingStageKeyRef.current = data.step_id;
      const base = history.slice(0, Number(maskEditorTarget.historyPosition) + 1);
      commitResult(nextResult, false, base);
      setShowMaskEditor(false);
      setMaskEditorStrokes([]);
      setMaskEditorRedo([]);
    } catch (err) {
      setError(err.message);
    } finally {
      finishProgressTask();
      setBusy(false);
    }
  }
  function selectGrain(event) {
    if (!activeResult?.grain_map_url) return;

    const rect = event.currentTarget.getBoundingClientRect();
    const image = event.currentTarget;
    const x = Math.floor((event.clientX - rect.left) * image.naturalWidth / rect.width);
    const y = Math.floor((event.clientY - rect.top) * image.naturalHeight / rect.height);
    const scratch = document.createElement('canvas');
    scratch.width = image.naturalWidth;
    scratch.height = image.naturalHeight;
    const ctx = scratch.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, 0, 0);
    const [r, g, b] = ctx.getImageData(x, y, 1, 1).data;
    setSelectedGrain(grainsByColor.get(`${r},${g},${b}`) || null);
  }

  function decodeManualGrain(event) {
    const mapImage = manualMapImageRef.current;
    const canvas = manualCanvasRef.current;
    if (!mapImage || !canvas) return null;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
    const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
    if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return null;
    const mapScratch = document.createElement('canvas');
    mapScratch.width = canvas.width;
    mapScratch.height = canvas.height;
    const mapCtx = mapScratch.getContext('2d', { willReadFrequently: true });
    mapCtx.drawImage(mapImage, 0, 0, canvas.width, canvas.height);
    try {
      const [mr, mg, mb] = mapCtx.getImageData(x, y, 1, 1).data;
      const grain = grainsByColor.get(`${mr},${mg},${mb}`);
      if (!grain) return null;
      return { id: grain.id, x, y, color: [mr, mg, mb] };
    } catch (err) {
      setError('Не удалось прочитать карту зёрен. Перезапустите расчёт или обновите страницу.');
      return null;
    }
  }

  function toggleManualGrain(event) {
    if (event.button !== 0) return;
    const hit = decodeManualGrain(event);
    if (!hit) return;
    setManualSelection((current) => (
      current.some((item) => item.id === hit.id)
        ? current.filter((item) => item.id !== hit.id)
        : [...current, hit]
    ));
  }

  function drawManualCanvas() {
    const canvas = manualCanvasRef.current;
    const mapImage = manualMapImageRef.current;
    if (!canvas || !mapImage || !showManualEditor || !activeResult?.grain_map_url) return;
    const ctx = canvas.getContext('2d');
    canvas.width = mapImage.naturalWidth;
    canvas.height = mapImage.naturalHeight;
    ctx.drawImage(mapImage, 0, 0);
    if (!manualSelection.length) return;

    let overlay;
    try {
      overlay = ctx.getImageData(0, 0, canvas.width, canvas.height);
    } catch (err) {
      setError('Не удалось подсветить выбранные зёрна из-за ограничения canvas. Обновите страницу и попробуйте снова.');
      return;
    }
    manualSelection.forEach((selection) => {
      paintConnectedColorRegion(overlay, canvas.width, canvas.height, selection);
    });
    ctx.putImageData(overlay, 0, 0);
  }

  function paintConnectedColorRegion(imageData, width, height, selection) {
    const { x, y, color } = selection;
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    const startIndex = (y * width + x) * 4;
    if (!sameColor(imageData.data, startIndex, color)) return;
    const visited = new Uint8Array(width * height);
    const stack = [[x, y]];
    visited[y * width + x] = 1;
    while (stack.length) {
      const [cx, cy] = stack.pop();
      const index = (cy * width + cx) * 4;
      if (!sameColor(imageData.data, index, color)) continue;
      imageData.data[index] = 255;
      imageData.data[index + 1] = 0;
      imageData.data[index + 2] = 0;
      imageData.data[index + 3] = 255;
      [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => {
        const nx = cx + dx;
        const ny = cy + dy;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) return;
        const offset = ny * width + nx;
        if (visited[offset]) return;
        visited[offset] = 1;
        const nIndex = offset * 4;
        if (sameColor(imageData.data, nIndex, color)) stack.push([nx, ny]);
      });
    }
  }

  function sameColor(data, index, color) {
    return data[index] === color[0] && data[index + 1] === color[1] && data[index + 2] === color[2];
  }

  async function applyManualMerge() {
    if (!activeResult?.grain_map_url || manualSelection.length < 2) return;
    setBusy(true);
    startProgressTask('manual_merge', 12000);
    setError('');
    try {
      const response = await fetch(`${API_URL}/manual-merge`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: result.id,
          grainIds: manualSelection.map((item) => item.id),
          currentMaskUrl: activeResult.mask_url,
          micronsPerPixel: activeResult.metrics.microns_per_pixel,
          minGrainSizeUm: Number(minGrainSizeUm),
          qualityOptions: qualityOptionsForPipeline(),
        }),
      });
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      commitResult({ ...result, ...data, segmentation_source: result.segmentation_source, alignment: { ...(result.alignment || {}), ...(data.alignment || {}) } }, false);
      setManualSelection([]);
      setShowManualEditor(false);
      setSelectedGrain(null);
    } catch (err) {
      setError(err.message);
    } finally {
      finishProgressTask();
      setBusy(false);
    }
  }

  function exportCurrentResult() {
    if (!result?.id) return;
    window.location.href = `${API_URL}/export/${result.id}.xlsx`;
  }

  async function clearDatabaseFromSettings() {
    const ok = window.confirm('Очистить всю базу данных: месторождения, анализы и зерна? Файлы изображений в outputs не удаляются.');
    if (!ok) return;
    setBusy(true);
    setError('');
    try {
      const response = await fetch(`${API_URL}/admin/clear-db`, { method: 'POST' });
      if (!response.ok) throw new Error(await response.text());
      setDashboard(null);
      setDeposits([]);
      setDepositName('');
      const depositsResponse = await fetch(`${API_URL}/deposits`);
      if (depositsResponse.ok) setDeposits(await depositsResponse.json());
      setResultVersion((version) => version + 1);
      setShowSettingsDialog(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function loadSavedAnalyses() {
    setSavedAnalysesLoading(true);
    setError('');
    try {
      const response = await fetch(`${API_URL}/analyses`);
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      setSavedAnalyses(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(err.message);
    } finally {
      setSavedAnalysesLoading(false);
    }
  }

  async function loadModelsPanel() {
    setModelsLoading(true);
    try {
      const response = await fetch(`${API_URL}/models`);
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      setModelsPanel({
        models: Array.isArray(data.models) ? data.models : [],
        training_jobs: Array.isArray(data.training_jobs) ? data.training_jobs : [],
        queue: data.queue || null,
        diagnostics: data.diagnostics || null,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setModelsLoading(false);
    }
  }

  async function startFineTuneJob() {
    setTrainingSubmitting(true);
    setError('');
    try {
      const response = await fetch(`${API_URL}/training/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jobType: 'fine_tune',
          modelId: trainingParams.modelId,
          datasetSource: 'approved_analyses',
          params: {
            epochs: Number(trainingParams.epochs),
            batchSize: Number(trainingParams.batchSize),
            learningRate: Number(trainingParams.learningRate),
            freezeEncoder: Boolean(trainingParams.freezeEncoder),
            dryRun: Boolean(trainingParams.dryRun),
          },
        }),
      });
      if (!response.ok) throw new Error(await response.text());
      await loadModelsPanel();
    } catch (err) {
      setError(err.message);
    } finally {
      setTrainingSubmitting(false);
    }
  }

  async function activateModelVersion(modelId) {
    if (!modelId) return;
    setError('');
    try {
      const response = await fetch(`${API_URL}/models/${modelId}/activate`, { method: 'POST' });
      if (!response.ok) throw new Error(await response.text());
      await loadModelsPanel();
    } catch (err) {
      setError(err.message);
    }
  }

  function updateTrainingParam(key, value) {
    setTrainingParams((current) => ({ ...current, [key]: value }));
  }

  function downloadSavedAnalysis(runId) {
    if (!runId) return;
    window.location.href = `${API_URL}/export/${runId}.xlsx`;
  }

  function toggleHistoryDeposit(name) {
    setSelectedDepositNames((current) => (
      current.includes(name) ? current.filter((item) => item !== name) : [...current, name]
    ));
  }

  function clearHistoryFilters() {
    setHistorySearch('');
    setHistoryDateFrom('');
    setHistoryDateTo('');
    setDepositSearch('');
    setSelectedDepositNames([]);
  }

  async function openSavedAnalysis(runId) {
    if (!runId) return;
    setBusy(true);
    setError('');
    try {
      const response = await fetch(`${API_URL}/analyses/${runId}`);
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      clearPreviousPreviewUrl();
      setPage('analysis');
      setImageUrl(data.prepared_image_url ? assetUrl(data.prepared_image_url) : '');
      setLine(data.calibration?.line || null);
      setDepositName(data.deposit_name || '');
      if (data.calibration?.microns) setMicrons(String(data.calibration.microns));
      const savedMinimumDiameter = data.min_grain_size_um ?? data.calibration?.min_grain_size_um;
      if (savedMinimumDiameter !== undefined) {
        setMinGrainSizeUm(String(savedMinimumDiameter));
      }
      setSelectedVariantId('');
      setSelectedGrain(null);
      const restoredHistory = restoreSavedHistory(data);
      const restoredResult = restoredHistory[restoredHistory.length - 1] || data;
      setResult(restoredResult);
      setHistory(restoredHistory);
      setHistoryIndex(restoredHistory.length - 1);
      setResultVersion((version) => version + 1);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function applyPostprocessSettings(nextSelectedVariantId = selectedVariantId) {
    if (!result || !activeResult?.metrics?.microns_per_pixel) return;

    setBusy(true);
    startProgressTask('reprocess', estimateReprocessMs());
    setError('');
    try {
      const response = await fetch(`${API_URL}/reprocess`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: result.id,
          micronsPerPixel: activeResult.metrics.microns_per_pixel,
          minGrainSizeUm: Number(minGrainSizeUm),
          removeCracks: removeCracksEnabled,
          completionOptions: completionOptionsForPipeline(),
          probabilityOptions: probabilityOptionsForPipeline(),
          grainGraphOptions: grainGraphOptionsForPipeline(),
          crackOptions: {
            colorThreshold: Number(crackSettings.colorThreshold),
            majority: Number(crackSettings.majority),
          },
          qualityOptions: qualityOptionsForPipeline(),
        }),
      });
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      setResult((current) => ({
        ...current,
        ...data,
        segmentation_source: current?.segmentation_source || data.segmentation_source,
        alignment: { ...(current?.alignment || {}), ...(data.alignment || {}) },
      }));
      setResultVersion((version) => version + 1);
      setSelectedVariantId(nextSelectedVariantId || data.default_variant_id || data.variants?.[0]?.variant_id || '');
      setSelectedGrain(null);
      setShowCompletionDialog(false);
      setShowCrackDialog(false);
    } catch (err) {
      setError(err.message);
    } finally {
      finishProgressTask();
      setBusy(false);
    }
  }

  function updateCompletionSetting(key, value) {
    setCompletionSettings((current) => ({ ...current, [key]: value }));
  }

  function updateThinningSetting(key, value) {
    setThinningSettings((current) => ({ ...current, [key]: value }));
  }

  function updatePruneSetting(key, value) {
    setPruneSettings((current) => ({ ...current, [key]: value }));
  }

  function updateCrackSetting(key, value) {
    setCrackSettings((current) => ({ ...current, [key]: value }));
  }

  function updateGrainGraphSetting(key, value) {
    setGrainGraphSettings((current) => ({ ...current, [key]: value }));
  }

  function updateQualitySetting(key, value) {
    setQualitySettings((current) => ({ ...current, [key]: value }));
  }

  function completionOptionsForPipeline() {
    return {
      directionalLength: Number(completionSettings.directionalLength),
      endpointBridgeDistance: Number(completionSettings.endpointBridgeDistance),
      softCloseMaxSize: Number(completionSettings.softCloseMaxSize),
      thicknessPx: Number(completionSettings.thicknessPx),
      ...probabilityOptionsForPipeline(),
    };
  }

  function probabilityOptionsForPipeline() {
    const strongThreshold = boundedNumber(completionSettings.strongThreshold, 0.7, 0.05, 0.99);
    return {
      strongThreshold,
      weakThreshold: boundedNumber(completionSettings.weakThreshold, Math.min(0.3, strongThreshold), 0.01, strongThreshold),
      maxPathStretch: boundedNumber(completionSettings.maxPathStretch, 2, 1, 5),
      maxGapDistance: boundedNumber(completionSettings.maxGapDistance, 64, 2, 240),
      turnPenalty: boundedNumber(completionSettings.turnPenalty, 0.35, 0, 5),
    };
  }

  function grainGraphOptionsForPipeline() {
    return {
      mergeThreshold: boundedNumber(grainGraphSettings.mergeThreshold, 0.48, 0, 1),
      seedSpacingPx: Math.round(boundedNumber(grainGraphSettings.seedSpacingPx, 24, 5, 96)),
      boundaryThreshold: boundedNumber(grainGraphSettings.boundaryThreshold, 0.5, 0.05, 0.95),
    };
  }

  function qualityOptionsForPipeline() {
    return {
      minBoundaryDensityPct: Number(qualitySettings.minBoundaryDensityPct),
      maxBoundaryDensityPct: Number(qualitySettings.maxBoundaryDensityPct),
      maxStepChangePct: Number(qualitySettings.maxStepChangePct),
      maxEndpointsPerMp: Number(qualitySettings.maxEndpointsPerMp),
      minGrainCount: Number(qualitySettings.minGrainCount),
    };
  }

  async function applyPipelineStep(operation, stepOptions = {}) {
    if (!result || !activeResult?.mask_url || !activeResult?.metrics?.microns_per_pixel) return;

    setBusy(true);
    startProgressTask(operation, estimatePipelineMs(operation));
    setError('');
    try {
      const completionOptions = completionOptionsForPipeline();
      const response = await fetch(`${API_URL}/pipeline-step`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: result.id,
          operation,
          currentMaskUrl: activeResult.mask_url,
          micronsPerPixel: activeResult.metrics.microns_per_pixel,
          minGrainSizeUm: Number(minGrainSizeUm),
          completionOptions,
          probabilityOptions: probabilityOptionsForPipeline(),
          grainGraphOptions: grainGraphOptionsForPipeline(),
          probabilitySensitivity: Number(stepOptions.probabilitySensitivity ?? probabilitySensitivity),
          crackOptions: {
            colorThreshold: Number(crackSettings.colorThreshold),
            majority: Number(crackSettings.majority),
          },
          pruneOptions: {
            maxBranchLength: Number(pruneSettings.maxBranchLength),
            thicknessPx: Number(pruneSettings.thicknessPx),
          },
          thinningOptions: {
            method: thinningSettings.method,
            thicknessPx: Number(thinningSettings.thicknessPx),
            cleanupMinArea: Number(thinningSettings.cleanupMinArea),
          },
          qualityOptions: qualityOptionsForPipeline(),
        }),
      });
      if (!response.ok) throw new Error(await readableResponseError(response, 'Не удалось обработать текущую маску.'));
      const data = await response.json();
      const nextResult = {
        ...result,
        ...data,
        segmentation_source: result.segmentation_source || data.segmentation_source,
        alignment: { ...(result.alignment || {}), ...(data.alignment || {}) },
      };
      if (data.step_id) {
        pendingStageKeyRef.current = data.step_id;
      }
      commitResult(nextResult);
      setSelectedVariantId('');
      setSelectedGrain(null);
    } catch (err) {
      setError(err.message);
    } finally {
      finishProgressTask();
      setBusy(false);
    }
  }

  const shellPageClass = page === 'dashboard' ? 'dashboardMain' : page === 'history' ? 'historyMain' : page === 'models' ? 'modelsMain' : 'analysisMain';
  const workspacePageClass = page === 'dashboard' ? 'dashboardWorkspace' : page === 'history' ? 'historyWorkspace' : page === 'models' ? 'modelsWorkspace' : '';

  return (
    <main className={`appShell ${shellPageClass}`}>
      {error && (
        <div className="topError">
          <span>{error}</span>
          <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть сообщение" onClick={() => setError('')}>
            <X size={16} />
          </button>
        </div>
      )}
      <ProgressToast task={progressTask} tick={progressTick} hasError={Boolean(error)} />
      <aside className="sidebar">
        <div className="brandBlock">
          <h1>Grain Analysis</h1>
        </div>

        <div className="navButtons">
          <button type="button" className={`navButton ${page === 'analysis' ? 'activeNavButton' : 'secondaryButton'}`} onClick={() => setPage('analysis')}>
            <Eye size={17} />
            Анализ
          </button>
          <button type="button" className={`navButton ${page === 'history' ? 'activeNavButton' : 'secondaryButton'}`} onClick={() => setPage('history')}>
            <History size={17} />
            История
          </button>
          <button type="button" className={`navButton ${page === 'dashboard' ? 'activeNavButton' : 'secondaryButton'}`} onClick={() => setPage('dashboard')}>
            <BarChart3 size={17} />
            Дашборд
          </button>
          <button type="button" className={`navButton ${page === 'models' ? 'activeNavButton' : 'secondaryButton'}`} onClick={() => setPage('models')}>
            <BrainCircuit size={17} />
            Модели
          </button>
        </div>

        {page === 'analysis' && (
          <>

        <button type="button" className="filePicker" onClick={() => setShowUploadDialog(true)}>
          <ImagePlus size={18} />
          <span>Загрузить данные</span>
        </button>

        <button type="button" className="filePicker" onClick={() => setShowSettingsDialog(true)}>
          <Settings size={18} />
          <span>Настройки</span>
        </button>

        <div className="readout">
          <span>Выбрано</span>
          <strong>{selectedDataLabel}</strong>
        </div>

        <label className="field">
          <span>Длина линии, мкм</span>
          <input value={microns} onChange={(e) => setMicrons(e.target.value)} type="number" min="0.001" step="0.001" />
        </label>

        <label className="field">
          <span>Месторождение</span>
          <input list="deposit-list" value={depositName} onChange={(e) => setDepositName(e.target.value)} placeholder="Введите или выберите" />
          <datalist id="deposit-list">
            {deposits.map((deposit) => <option key={deposit.id} value={deposit.name} />)}
          </datalist>
        </label>

        <label className="field">
          <span>Мин. экв. диаметр зерна, мкм</span>
          <input value={minGrainSizeUm} onChange={(e) => setMinGrainSizeUm(e.target.value)} type="number" min="0" step="0.1" />
          <small>При обрезке ветвей замкнутые области меньшего диаметра объединяются с одним соседом через наиболее слабую границу. Они также не входят в итоговый расчёт. Укажите 0, чтобы отключить фильтр.</small>
        </label>

        <div className="readout">
          <span>Линия</span>
          <strong>{lineLength ? `${lineLength.toFixed(1)} px` : 'не задана'}</strong>
        </div>

        <div className="actions">
          <button type="button" onClick={process} disabled={busy}>
            <Play size={17} />
            {busy ? 'Обработка...' : 'Обработать'}
          </button>
          <button type="button" className="iconButton" title="Сбросить линию" aria-label="Сбросить линию" onClick={() => setLine(null)}>
            <RotateCcw size={17} />
          </button>
        </div>

        <section className="postprocessPanel">
          <h2>Пошаговая обработка</h2>
          <div className="historyButtons">
            <button type="button" className="secondaryButton" disabled={!canStepBack || busy} onClick={stepBack}>
              Назад
            </button>
            <button type="button" className="secondaryButton" disabled={!canStepForward || busy} onClick={stepForward}>
              Вперёд
            </button>
          </div>
          <p className="pipelineHint">
            {activeResult
              ? `Шаг ${historyIndex + 1} из ${history.length}: ${activeResult.operation_label || 'текущая маска'}`
              : 'Сначала запустите ECPN, затем применяйте операции в любом порядке.'}
          </p>
          {activeResult?.calculated && canStepBack && (
            <button type="button" className="secondaryButton calculationBackButton" disabled={busy} onClick={stepBack}>
              <Undo2 size={16} />
              Вернуться к маске до расчёта
            </button>
          )}
          {activeResult?.calculated && (
            <p className="pipelineHint">Расчёт сохранён отдельным шагом. Вернитесь назад, измените маску и запустите расчёт снова — будет создана новая ветка истории.</p>
          )}
          <div className="stepButtons">
            <button type="button" className="primaryButton oneClickButton" disabled={!activeResult?.probability_url || busy} onClick={() => applyPipelineStep('one_click')}>
              <BrainCircuit size={17} />
              Автоматически подготовить границы
            </button>
            <p className="oneClickHint">Все преобразования за один шаг: сильные границы ECPN → ширина около 3 px → достраивание коротких разрывов → удаление незамкнутых ветвей. После этого маску можно проверить и исправить вручную.</p>
            <button type="button" className="secondaryButton" disabled={!currentMaskEditorTarget || busy} onClick={() => openMaskEditor(currentMaskEditorTarget)}>
              <Edit3 size={16} />
              Ручное исправление текущей маски
            </button>
            <button type="button" className="primaryButton oneClickButton" disabled={!activeResult || busy} onClick={() => applyPipelineStep('calculate')}>
              <BarChart3 size={17} />
              Рассчитать все зёрна
            </button>
            <p className="oneClickHint">Расчёт использует именно текущую маску и включает зёрна у внешнего белого контура. Минимальный диаметр слева остаётся фильтром; укажите 0, чтобы не отбрасывать мелкие области.</p>
            {activeResult?.calculated && !canStepForward && (
              <button type="button" className="secondaryButton" disabled={busy} onClick={exportCurrentResult}>
                <Download size={16} />
                Выгрузить XLSX
              </button>
            )}
          </div>
          {operationHistory.length > 0 && (
            <details className="operationHistory" open>
              <summary><History size={17} /> Последовательность операций в БД ({operationHistory.length})</summary>
              <ol>
                {operationHistory.map((step, index) => {
                  const details = operationDetails(step);
                  return (
                    <li key={step.step_id || `${step.operation}-${index}`}>
                      <div>
                        <span>#{step.sequence || index + 1}</span>
                        <strong>{step.label || step.operation || 'Операция'}</strong>
                        {step.recorded_at && <time>{formatDateTime(step.recorded_at)}</time>}
                      </div>
                      {details && <small>{details}</small>}
                    </li>
                  );
                })}
              </ol>
            </details>
          )}
        </section>

        {activeResult && (
          <section className="result">
            <h2>Результат</h2>
            <dl>
              <dt>Источник</dt>
              <dd>{activeResult.segmentation_source}</dd>
              <dt>Вариант</dt>
              <dd>{activeResult.variant_label || activeResult.variant_id}</dd>
              <dt>Область</dt>
              <dd>{activeResult.alignment.prepared_size.width}×{activeResult.alignment.prepared_size.height}</dd>
              <dt>Intercept-сегментов</dt>
              <dd>{activeResult.metrics.segments} / {activeResult.metrics.segments_before_filter}</dd>
              <dt>Зерен</dt>
              <dd>{activeResult.grain_summary.grains} / {activeResult.grain_summary.grains_before_filter}</dd>
              <dt>Из них краевых</dt>
              <dd>{activeResult.grain_summary.included_edge_grains || 0}</dd>
              <dt>Мелких залито</dt>
              <dd>{activeResult.grain_summary.filled_small_grains || 0}</dd>
              <dt>Средний размер</dt>
              <dd>{activeResult.metrics.mean_um.toFixed(2)} мкм</dd>
              <dt>Трещин удалено</dt>
              <dd>{activeResult.cracks.removed_crack_components}</dd>
              {normalizeQualityControl(activeResult.quality_control, activeResult.confidence) && (
                <>
                  <dt>Контроль качества</dt>
                  <dd>{qualityStatusLabel(normalizeQualityControl(activeResult.quality_control, activeResult.confidence)?.status)}</dd>
                </>
              )}
            </dl>
          </section>
        )}

        {result?.variants?.length > 1 && (
          <section className="postprocessPanel variantPanel">
            <h2>Достраивание линий</h2>
            <div className="variantButtons">
              {result?.variants?.map((variant) => (
                <button
                  key={variant.variant_id}
                  type="button"
                  className={`variantButton ${activeResult?.variant_id === variant.variant_id ? 'activeVariantButton' : ''}`}
                  title={variant.variant_description}
                  onClick={() => {
                    setSelectedVariantId(variant.variant_id);
                    setSelectedGrain(null);
                  }}
                >
                  {variant.variant_label}
                </button>
              ))}
            </div>
          </section>
        )}

        {selectedGrain && (
          <section className="result grainDetails">
            <h2>Зерно #{selectedGrain.id}</h2>
            <dl>
              <dt>Площадь</dt>
              <dd>{selectedGrain.area_um2.toFixed(2)} мкм²</dd>
              <dt>Экв. диаметр</dt>
              <dd>{selectedGrain.equivalent_diameter_um.toFixed(2)} мкм</dd>
              <dt>Положение</dt>
              <dd>{selectedGrain.touches_roi_edge ? 'краевое зерно' : 'внутреннее зерно'}</dd>
              <dt>Периметр</dt>
              <dd>{selectedGrain.perimeter_um.toFixed(2)} мкм</dd>
              <dt>Большая ось</dt>
              <dd>{selectedGrain.major_axis_um.toFixed(2)} мкм</dd>
              <dt>Малая ось</dt>
              <dd>{selectedGrain.minor_axis_um.toFixed(2)} мкм</dd>
              <dt>Aspect ratio</dt>
              <dd>{selectedGrain.aspect_ratio.toFixed(2)}</dd>
              <dt>Circularity</dt>
              <dd>{selectedGrain.circularity.toFixed(2)}</dd>
            </dl>
          </section>
        )}
          </>
        )}
        {page === 'dashboard' && (
          <section className="postprocessPanel">
            <h2>Дашборд</h2>
            <button type="button" className="secondaryButton" onClick={() => {
              setDashboard(null);
              fetch(`${API_URL}/dashboard`).then((response) => response.json()).then(setDashboard).catch((err) => setError(err.message));
            }}>
              Обновить
            </button>
          </section>
        )}
        {page === 'history' && (
          <section className="postprocessPanel">
            <h2>Предыдущие анализы</h2>
            <p className="pipelineHint">
              {savedAnalysesLoading
                ? 'Загружаю список сохранённых расчётов...'
                : `${filteredSavedAnalyses.length} из ${savedAnalyses.length} анализов показано`}
            </p>
            <button type="button" className="secondaryButton" onClick={loadSavedAnalyses} disabled={savedAnalysesLoading}>
              Обновить
            </button>
          </section>
        )}
        {page === 'models' && (
          <section className="postprocessPanel">
            <h2>Модели</h2>
            <p className="pipelineHint">
              {modelsLoading ? 'Загружаю реестр моделей...' : `${modelRows.length} версий моделей, ${trainingJobs.length} задач`}
            </p>
            <button type="button" className="secondaryButton" onClick={loadModelsPanel} disabled={modelsLoading}>
              Обновить
            </button>
            <label className="field">
              <span>Базовая модель</span>
              <select value={trainingParams.modelId} onChange={(event) => updateTrainingParam('modelId', event.target.value)}>
                {modelRows.map((model) => (
                  <option key={model.id} value={model.id}>{model.name}</option>
                ))}
              </select>
            </label>
            <div className="fieldGrid">
              <label className="field">
                <span>Эпохи</span>
                <input value={trainingParams.epochs} onChange={(event) => updateTrainingParam('epochs', event.target.value)} type="number" min="1" max="200" />
              </label>
              <label className="field">
                <span>Размер пакета</span>
                <input value={trainingParams.batchSize} onChange={(event) => updateTrainingParam('batchSize', event.target.value)} type="number" min="1" max="32" />
              </label>
            </div>
            <label className="field">
              <span>Скорость обучения</span>
              <input value={trainingParams.learningRate} onChange={(event) => updateTrainingParam('learningRate', event.target.value)} type="number" min="0.000001" step="0.00001" />
            </label>
            <label className="checkboxLine">
              <input type="checkbox" checked={trainingParams.freezeEncoder} onChange={(event) => updateTrainingParam('freezeEncoder', event.target.checked)} />
              <span>Заморозить энкодер</span>
            </label>
            <label className="checkboxLine">
              <input type="checkbox" checked={trainingParams.dryRun} onChange={(event) => updateTrainingParam('dryRun', event.target.checked)} />
              <span>Пробный запуск</span>
            </label>
            <button type="button" onClick={startFineTuneJob} disabled={trainingSubmitting || !trainingParams.modelId}>
              <Play size={17} />
              {trainingSubmitting ? 'Добавляю в очередь...' : 'Запустить дообучение'}
            </button>
          </section>
        )}
      </aside>

      <section className={`workspace ${workspacePageClass} columns-${imagesPerRow}`} style={{ '--output-columns': imagesPerRow }}>
        {page === 'dashboard' ? (
          <div className="dashboardContent">
            <div>
              <h2>Аналитика</h2>
              <p>Учитывается последний результат для каждого уникального изображения в месторождении.</p>
            </div>

            {!dashboard && <p>Загрузка...</p>}
            {dashboard && (
              <>
                <section className="dashboardBand">
                  <h2>Месторождения</h2>
                  {(dashboard.deposits || []).length === 0 && <p>Пока нет рассчитанных изображений.</p>}
                  <div className="barChart">
                    {(dashboard.deposits || []).map((item) => {
                      const maxValue = Math.max(1, ...(dashboard.deposits || []).map((row) => row.grains || 0));
                      const isSelected = String(selectedDashboardDeposit?.id) === String(item.id);
                      return (
                        <button
                          type="button"
                          className={`barRow depositBarRow dashboardDepositButton ${isSelected ? 'activeDashboardDepositButton' : ''}`.trim()}
                          key={item.id}
                          onClick={() => setSelectedDashboardDepositId(String(item.id))}
                        >
                          <span>{item.name}</span>
                          <div><i style={{ width: `${Math.max(3, ((item.grains || 0) / maxValue) * 100)}%` }} /></div>
                          <strong>{item.grains}</strong>
                          <em>{item.dominant_class?.text || 'Нет данных'}</em>
                        </button>
                      );
                    })}
                  </div>
                </section>

                <section className="dashboardBand">
                  <h2>Классы размеров</h2>
                  {dashboardClassDistributionRows.some((row) => row.count > 0) && (
                    <DistributionChart rows={dashboardClassDistributionRows} variant="dashboard" />
                  )}
                  <div className="barChart compactClassBars">
                    {(dashboardClassesForChart || []).map((item) => {
                      const maxValue = Math.max(1, ...(dashboardClassesForChart || []).map((row) => row.count || 0));
                      return (
                        <div className="barRow" key={item.name}>
                          <span>{item.name}</span>
                          <div><i style={{ width: `${Math.max(3, ((item.count || 0) / maxValue) * 100)}%` }} /></div>
                          <strong>{item.count}</strong>
                        </div>
                      );
                    })}
                  </div>
                </section>

                <section className="dashboardBand">
                  <h2>Образцы</h2>
                  {(dashboard.samples || []).length === 0 && <p>Расчётов по образцам пока нет.</p>}
                  <div className="sampleTable">
                    {(dashboard.samples || []).map((item) => (
                      <div key={item.run_id}>
                        <span>{item.deposit}</span>
                        <span>{item.source_name}</span>
                        <span>{item.grains} зёрен</span>
                        <span>{item.mean_um.toFixed(1)} мкм</span>
                        <strong>{item.dominant_class?.text || 'Нет данных'}</strong>
                        <button type="button" className="secondaryButton compactButton" disabled={item.files_available === false} onClick={() => openSavedAnalysis(item.run_id)}>
                          Открыть
                        </button>
                      </div>
                    ))}
                  </div>
                </section>
              </>
            )}
          </div>
        ) : page === 'history' ? (
          <div className="historyContent">
            <header className="historyHeader">
              <div>
                <h2>История анализов</h2>
                <p>Сохранённые результаты можно отфильтровать, открыть для просмотра этапов или скачать таблицу XLSX.</p>
              </div>
              <button type="button" className="secondaryButton" onClick={loadSavedAnalyses} disabled={savedAnalysesLoading}>
                <History size={16} />
                {savedAnalysesLoading ? 'Обновление...' : 'Обновить'}
              </button>
            </header>

            <section className="historyFilters" aria-label="Фильтры истории анализов">
              <label className="field historySearchField">
                <span>Поиск</span>
                <div className="inputWithIcon">
                  <Search size={16} />
                  <input
                    value={historySearch}
                    onChange={(event) => setHistorySearch(event.target.value)}
                    placeholder="Название файла, месторождение, ID"
                  />
                </div>
              </label>

              <label className="field">
                <span>Дата от</span>
                <input value={historyDateFrom} onChange={(event) => setHistoryDateFrom(event.target.value)} type="date" />
              </label>

              <label className="field">
                <span>Дата до</span>
                <input value={historyDateTo} onChange={(event) => setHistoryDateTo(event.target.value)} type="date" />
              </label>

              <div className="depositFilterPanel">
                <label className="field">
                  <span>Месторождения</span>
                  <input
                    value={depositSearch}
                    onChange={(event) => setDepositSearch(event.target.value)}
                    placeholder="Найти в списке"
                  />
                </label>

                {selectedDepositNames.length > 0 && (
                  <div className="selectedDepositChips">
                    {selectedDepositNames.map((name) => (
                      <button key={name} type="button" className="filterChip" onClick={() => toggleHistoryDeposit(name)}>
                        {name}
                        <X size={14} />
                      </button>
                    ))}
                  </div>
                )}

                <div className="depositChecklist">
                  {visibleHistoryDeposits.length === 0 && <p>Подходящих месторождений нет.</p>}
                  {visibleHistoryDeposits.map((name) => (
                    <label className="checkboxLine" key={name}>
                      <input
                        type="checkbox"
                        checked={selectedDepositNames.includes(name)}
                        onChange={() => toggleHistoryDeposit(name)}
                      />
                      <span>{name}</span>
                    </label>
                  ))}
                </div>
              </div>
            </section>

            <div className="historyToolbar">
              <div>
                <strong>{filteredSavedAnalyses.length}</strong>
                <span>найдено из {savedAnalyses.length}</span>
              </div>
              <button type="button" className="secondaryButton compactButton" onClick={clearHistoryFilters}>
                Сбросить фильтры
              </button>
            </div>

            {savedAnalysesLoading && <p>Загрузка истории...</p>}
            {!savedAnalysesLoading && filteredSavedAnalyses.length === 0 && (
              <section className="emptyHistory">
                <FolderOpen size={32} />
                <h2>Анализы не найдены</h2>
                <p>Измените даты, месторождения или текст поиска.</p>
              </section>
            )}

            {!savedAnalysesLoading && filteredSavedAnalyses.length > 0 && (
              <div className="analysisGrid">
                {filteredSavedAnalyses.map((item) => {
                  const previewUrl = analysisPreviewUrl(item);
                  return (
                    <article
                      key={item.run_id}
                      className={`analysisCard ${item.files_available === false ? 'unavailableAnalysisCard' : ''}`}
                      role={item.files_available === false ? undefined : 'button'}
                      tabIndex={item.files_available === false ? -1 : 0}
                      onClick={() => item.files_available === false ? setError('Файлы этого анализа отсутствуют на диске. Запись сохранена только в базе данных.') : openSavedAnalysis(item.run_id)}
                      onKeyDown={(event) => {
                        if (item.files_available !== false && (event.key === 'Enter' || event.key === ' ')) {
                          event.preventDefault();
                          openSavedAnalysis(item.run_id);
                        }
                      }}
                    >
                      <div className="analysisThumb">
                        {previewUrl ? (
                          <img src={assetUrl(previewUrl)} alt={`Превью анализа ${item.source_name || item.run_id}`} />
                        ) : (
                          <div className="missingAnalysisFiles"><FolderOpen size={30} /><span>{item.files_available === false ? 'Файлы отсутствуют' : 'Нет превью'}</span></div>
                        )}
                      </div>
                      <div className="analysisCardBody">
                        <div className="analysisCardTitle">
                          <span>{item.deposit || 'Месторождение не указано'}</span>
                          <strong>{item.source_name || item.run_id}</strong>
                        </div>
                        <div className="analysisDate">
                          <CalendarDays size={15} />
                          <span>{formatDateTime(item.created_at)}</span>
                        </div>
                        <dl className="analysisMeta">
                          <dt>Зёрен</dt>
                          <dd>{item.grains || 0}</dd>
                          <dt>Средний размер</dt>
                          <dd>{Number(item.mean_um || 0).toFixed(1)} мкм</dd>
                          <dt>Состояние</dt>
                          <dd>{item.files_available === false ? 'файлы недоступны' : statusLabel(item.status, item.calculated)}</dd>
                        </dl>
                        <div className="analysisCardFooter">
                          <span>ID {item.run_id.slice(0, 8)}</span>
                          <button
                            type="button"
                            className="secondaryButton compactButton"
                            onClick={(event) => {
                              event.stopPropagation();
                              downloadSavedAnalysis(item.run_id);
                            }}
                          >
                            <FileSpreadsheet size={16} />
                            XLSX
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        ) : page === 'models' ? (
          <div className="modelsContent">
            <header className="historyHeader">
              <div>
                <h2>Реестр моделей</h2>
                <p>Здесь находятся активные веса ECPN, кандидатные версии и задачи дообучения в очереди.</p>
              </div>
              <button type="button" className="secondaryButton" onClick={loadModelsPanel} disabled={modelsLoading}>
                <Activity size={16} />
                {modelsLoading ? 'Обновляю...' : 'Обновить'}
              </button>
            </header>

            <section className="modelsSummary">
              <div>
                <span>Очередь</span>
                <strong>{modelsPanel.queue?.backend || 'Celery'}</strong>
                <em>{modelsPanel.queue?.broker || 'Redis'}</em>
              </div>
              <div>
                <span>Активные</span>
                <strong>{activeModelRows.length}</strong>
                <em>версий моделей</em>
              </div>
              <div>
                <span>Задачи</span>
                <strong>{trainingJobs.length}</strong>
                <em>последние записи</em>
              </div>
            </section>

            <section className="dashboardBand">
              <h2>Проверка весов</h2>
              <div className="diagnosticGrid">
                {['single', 'multi_7', 'model_code', 'runtime'].map((key) => {
                  const diagnostic = modelDiagnostics[key] || {};
                  const resolvedPath = diagnostic.resolved_path || diagnostic.path;
                  return (
                    <article className="diagnosticCard" key={key}>
                      <div className="diagnosticHeader">
                        <strong>{modelDiagnosticLabel(key)}</strong>
                        <span className={`statusPill ${diagnostic.exists ? 'status-active' : 'status-failed'}`}>
                          {diagnostic.exists ? 'найдено' : 'не найдено'}
                        </span>
                      </div>
                      <dl>
                        {key === 'runtime' ? (
                          <>
                            <dt>Torch</dt>
                            <dd>{diagnostic.torch || 'не определен'}</dd>
                            <dt>Torchvision</dt>
                            <dd>{diagnostic.torchvision || 'не определен'}</dd>
                            <dt>Timm</dt>
                            <dd>{diagnostic.timm || 'не определен'}</dd>
                          </>
                        ) : (
                          <>
                            <dt>Активная запись</dt>
                            <dd>{diagnostic.active_model || 'встроенная по умолчанию'}</dd>
                            <dt>Используется</dt>
                            <dd title={resolvedPath || ''}>{compactPath(resolvedPath)}</dd>
                          </>
                        )}
                        {diagnostic.requested_path && (
                          <>
                            <dt>Запрошено</dt>
                            <dd title={diagnostic.requested_path}>{compactPath(diagnostic.requested_path)}</dd>
                          </>
                        )}
                        {diagnostic.error && (
                          <>
                            <dt>Ошибка</dt>
                            <dd>{diagnostic.error}</dd>
                          </>
                        )}
                      </dl>
                    </article>
                  );
                })}
              </div>
            </section>

            <section className="dashboardBand">
              <h2>Версии моделей</h2>
              {!modelRows.length && <p>В реестре пока нет моделей.</p>}
              <div className="modelGrid">
                {modelRows.map((model) => (
                  <article className="modelCard" key={model.id}>
                    <div className="modelCardHeader">
                      <div>
                        <h3>{model.name}</h3>
                        <p>{model.architecture} · {modelInputTypeLabel(model.input_type)}</p>
                      </div>
                      <span className={`statusPill status-${model.status}`}>{modelStatusLabel(model.status)}</span>
                    </div>
                    <dl>
                      <dt>Веса</dt>
                      <dd>{model.weights_path || 'не назначены'}</dd>
                      <dt>Описание</dt>
                      <dd>{model.notes || '—'}</dd>
                    </dl>
                    <button type="button" className="secondaryButton" disabled={model.status === 'active'} onClick={() => activateModelVersion(model.id)}>
                      Сделать активной
                    </button>
                  </article>
                ))}
              </div>
            </section>

            <section className="dashboardBand">
              <h2>Задачи обучения</h2>
              {!trainingJobs.length && <p>Задач обучения пока нет.</p>}
              <div className="jobList">
                {trainingJobs.map((job) => (
                  <article className="jobRow" key={job.id}>
                    <div>
                      <strong>{trainingJobLabel(job.job_type)}</strong>
                      <span>ID {job.id.slice(0, 8)} · {datasetSourceLabel(job.dataset_source)}</span>
                    </div>
                    <span className={`statusPill status-${job.status}`}>{modelStatusLabel(job.status)}</span>
                    <div className="jobProgress">
                      <i style={{ width: `${Math.max(2, Number(job.progress?.percent || 0))}%` }} />
                    </div>
                    <em>{jobProgressStageLabel(job.progress?.stage)} · {Number(job.progress?.percent || 0)}%</em>
                    {job.logs?.length > 0 && <p>{job.logs[job.logs.length - 1].message}</p>}
                  </article>
                ))}
              </div>
            </section>
          </div>
        ) : (
          <>
        {!activeResult && (
          <div className="canvasWrap">
            {!imageUrl && <div className="empty">Загрузите данные</div>}
            {imageUrl && (
              <ZoomPane className="canvasZoomPane" resetKey={imageUrl}>
                <img ref={imageRef} src={imageUrl} onLoad={drawCanvas} alt="" />
                <canvas
                  ref={canvasRef}
                  onPointerDown={onCanvasDown}
                  onPointerMove={onCanvasMove}
                  onPointerUp={onCanvasUp}
                  onPointerCancel={() => {
                    setDraftStart(null);
                    setDraftEnd(null);
                  }}
                />
              </ZoomPane>
            )}
          </div>
        )}

        {activeResult && activeStage && (
          <section className="stageViewer">
            <aside className="stageRail">
              <div>
                <h2>Этапы анализа</h2>
                <p>Выберите шаг, чтобы посмотреть один результат и понять, что именно он показывает.</p>
              </div>
              <div className="stageList">
                {outputStages.map((stage, index) => (
                  <button
                    key={stage.key}
                    type="button"
                    className={`stageButton ${stage.key === activeStage.key ? 'activeStageButton' : ''}`}
                    onClick={() => setActiveStageKey(stage.key)}
                  >
                    <span>{index + 1}</span>
                    <strong>{stage.label}</strong>
                    <div className="stageBadges">
                      <QualityBadge qualityControl={stage.qualityControl} legacyConfidence={stage.legacyConfidence} />
                      {stage.current && <em>текущий</em>}
                    </div>
                  </button>
                ))}
              </div>
            </aside>

            <figure className="stagePreview">
              <div className="stageImageWrap">
                {activeStage.kind === 'calibration' ? (
                  <div className="canvasWrap stageCanvasWrap">
                    {imageUrl && (
                      <ZoomPane className="canvasZoomPane" resetKey={`${activeStage.key}-${imageUrl}`}>
                        <img ref={imageRef} src={imageUrl} onLoad={drawCanvas} alt="" />
                        <canvas
                          ref={canvasRef}
                          onPointerDown={onCanvasDown}
                          onPointerMove={onCanvasMove}
                          onPointerUp={onCanvasUp}
                          onPointerCancel={() => {
                            setDraftStart(null);
                            setDraftEnd(null);
                          }}
                        />
                      </ZoomPane>
                    )}
                  </div>
                ) : activeStage.kind === 'probability' ? (
                  <ProbabilityPreview
                    probabilityUrl={activeStage.probabilityUrl}
                    agreementUrl={activeStage.agreementUrl}
                    agreementStats={activeStage.agreementStats}
                    sensitivity={probabilitySensitivity}
                    onSensitivityChange={setProbabilitySensitivity}
                    onApply={() => applyPipelineStep('threshold_ecpn', { probabilitySensitivity })}
                    assetUrl={assetUrl}
                    busy={busy}
                    canApply={Boolean(activeResult.mask_url)}
                    resetKey={`${activeStage.probabilityUrl}-${resultVersion}`}
                  />
                ) : activeStage.key === 'prepared' && stageSourceImage ? (
                  <div className="stagePreparedViewer">
                    {manualSourceImages.length > 1 && (
                      <div className="stagePreparedHeader">
                        <button
                          type="button"
                          className="iconButton"
                          title="Предыдущее изображение"
                          aria-label="Предыдущее изображение"
                          onClick={() => stepStageSource(-1)}
                        >
                          <ChevronLeft size={18} />
                        </button>
                        <strong>{stageSourceImage.label}</strong>
                        <button
                          type="button"
                          className="iconButton"
                          title="Следующее изображение"
                          aria-label="Следующее изображение"
                          onClick={() => stepStageSource(1)}
                        >
                          <ChevronRight size={18} />
                        </button>
                      </div>
                    )}
                    <ZoomPane className="stageZoomPane" resetKey={`prepared-${stageSourceImage.url}-${stageSourceIndex}-${resultVersion}`}>
                      <img
                        src={assetUrl(stageSourceImage.url)}
                        alt={`Подготовленный фрагмент ${stageSourceImage.index + 1}`}
                      />
                    </ZoomPane>
                  </div>
                ) : (
                  <ZoomPane className="stageZoomPane" resetKey={`${activeStage.key}-${activeStage.url}-${resultVersion}`}>
                    <img
                      crossOrigin={activeStage.crossOrigin}
                      src={assetUrl(activeStage.url)}
                      alt={activeStage.alt}
                      onClick={activeStage.selectableGrain ? selectGrain : activeStage.onClick}
                    />
                  </ZoomPane>
                )}
              </div>
              <figcaption>
                <strong>{activeStage.label}</strong>
                <span>{activeStage.description}</span>
                <QualityControlBlock qualityControl={activeStage.qualityControl} legacyConfidence={activeStage.legacyConfidence} />
              </figcaption>
            </figure>
          </section>
        )}

          </>
        )}
      </section>

      <aside className="detailsPanel">
        <div>
          <h2>Характеристики</h2>
          <p>{activeResult ? 'Расчёт по выбранному варианту маски' : 'Результаты появятся после обработки'}</p>
        </div>

        {activeResult && (
          <section className="detailsBlock summaryBlock">
            <dl>
              <dt>Вариант</dt>
              <dd>{activeResult.variant_label || activeResult.variant_id}</dd>
              <dt>Зёрен</dt>
              <dd>{activeResult.grain_summary.grains}</dd>
              <dt>Средний размер</dt>
              <dd>{activeResult.metrics.mean_um.toFixed(2)} мкм</dd>
              <dt>Медиана</dt>
              <dd>{activeResult.metrics.median_um.toFixed(2)} мкм</dd>
              <dt>Мин / макс</dt>
              <dd>{activeResult.metrics.min_um.toFixed(2)} / {activeResult.metrics.max_um.toFixed(2)} мкм</dd>
              <dt>Ст. отклонение</dt>
              <dd>{activeResult.metrics.std_um.toFixed(2)} мкм</dd>
              <dt>Сегментов</dt>
              <dd>{activeResult.metrics.segments} / {activeResult.metrics.segments_before_filter}</dd>
              <dt>Мелких удалено</dt>
              <dd>{activeResult.grain_summary.filled_small_grains || 0}</dd>
              <dt>Трещин удалено</dt>
              <dd>{activeResult.cracks.removed_crack_components}</dd>
              {normalizeQualityControl(activeResult.quality_control, activeResult.confidence) && (
                <>
                  <dt>Контроль качества</dt>
                  <dd>{qualityStatusLabel(normalizeQualityControl(activeResult.quality_control, activeResult.confidence)?.status)}</dd>
                </>
              )}
            </dl>
          </section>
        )}

        {activeResult?.classification?.length > 0 && (
          <section className="detailsBlock summaryBlock">
            <h2>Классификация размеров</h2>
            <dl>
              {activeResult.classification.map((row) => (
                <React.Fragment key={`${row.label}-${row.range}`}>
                  <dt>{row.label} {row.range}</dt>
                  <dd>{row.count} ({(row.share * 100).toFixed(1)}%)</dd>
                </React.Fragment>
              ))}
            </dl>
          </section>
        )}

        {selectedGrain && (
          <section className="detailsBlock grainDetails">
            <h2>Зерно #{selectedGrain.id}</h2>
            <dl>
              <dt>Площадь</dt>
              <dd>{selectedGrain.area_um2.toFixed(2)} мкм²</dd>
              <dt>Экв. диаметр</dt>
              <dd>{selectedGrain.equivalent_diameter_um.toFixed(2)} мкм</dd>
              <dt>Положение</dt>
              <dd>{selectedGrain.touches_roi_edge ? 'краевое зерно' : 'внутреннее зерно'}</dd>
              <dt>Класс</dt>
              <dd>{selectedGrain.size_class?.label} {selectedGrain.size_class?.range}</dd>
              <dt>Периметр</dt>
              <dd>{selectedGrain.perimeter_um.toFixed(2)} мкм</dd>
              <dt>Большая ось</dt>
              <dd>{selectedGrain.major_axis_um.toFixed(2)} мкм</dd>
              <dt>Малая ось</dt>
              <dd>{selectedGrain.minor_axis_um.toFixed(2)} мкм</dd>
              <dt>Aspect ratio</dt>
              <dd>{selectedGrain.aspect_ratio.toFixed(2)}</dd>
              <dt>Circularity</dt>
              <dd>{selectedGrain.circularity.toFixed(2)}</dd>
            </dl>
          </section>
        )}
      </aside>


      {showMaskEditor && maskEditorTarget?.maskUrl && (
        <div className="modalBackdrop">
          <div className="modal maskEditorModal">
            <div className="modalHeader">
              <div>
                <h2>Редактор маски</h2>
                <p>{maskEditorTarget.label}</p>
              </div>
              <button type="button" className="iconButton" title="Закрыть" onClick={() => setShowMaskEditor(false)}><X size={18} /></button>
            </div>
            <div className="maskEditorToolbar">
              <button type="button" className={maskEditorTool === 'draw' ? 'activeTool' : 'secondaryButton'} onClick={() => setMaskEditorTool('draw')}><Pencil size={16} /> Рисовать</button>
              <button type="button" className={maskEditorTool === 'erase' ? 'activeTool' : 'secondaryButton'} onClick={() => setMaskEditorTool('erase')}><Eraser size={16} /> Стирать</button>
              <button type="button" className={maskEditorMode === 'free' ? 'activeTool' : 'secondaryButton'} onClick={() => setMaskEditorMode('free')}><Edit3 size={16} /> Кисть</button>
              <button type="button" className={maskEditorMode === 'line' ? 'activeTool' : 'secondaryButton'} onClick={() => setMaskEditorMode('line')}><Minus size={16} /> Прямая</button>
              <label><span>Толщина, px</span><input type="number" min="1" max="100" value={maskEditorWidth} onChange={(event) => setMaskEditorWidth(event.target.value)} /></label>
              <button type="button" className="secondaryButton" disabled={!maskEditorStrokes.length} onClick={undoMaskStroke}><Undo2 size={16} /> Отменить штрих</button>
              <button type="button" className="secondaryButton" disabled={!maskEditorRedo.length} onClick={redoMaskStroke}><Redo2 size={16} /> Вернуть штрих</button>
              <div className="maskEditorOverlayControls">
                <button
                  type="button"
                  className={maskEditorOverlayEnabled ? 'activeTool' : 'secondaryButton'}
                  disabled={!maskEditorSourceImage}
                  onClick={() => setMaskEditorOverlayEnabled((enabled) => !enabled)}
                >
                  <Eye size={16} />
                  {maskEditorOverlayEnabled ? 'Кадр + маска' : 'Только маска'}
                </button>
                <label>
                  <span>Яркость маски</span>
                  <input
                    type="range"
                    min="0.2"
                    max="1"
                    step="0.05"
                    value={maskEditorOverlayOpacity}
                    disabled={!maskEditorOverlayEnabled}
                    onChange={(event) => setMaskEditorOverlayOpacity(event.target.value)}
                  />
                </label>
                {manualSourceImages.length > 1 && (
                  <div className="maskEditorPager">
                    <button type="button" className="iconButton" title="Предыдущий кадр" aria-label="Предыдущий кадр" onClick={() => stepMaskEditorSource(-1)}>
                      <ChevronLeft size={18} />
                    </button>
                    <span>Кадр {maskEditorSourceImage?.label}</span>
                    <button type="button" className="iconButton" title="Следующий кадр" aria-label="Следующий кадр" onClick={() => stepMaskEditorSource(1)}>
                      <ChevronRight size={18} />
                    </button>
                  </div>
                )}
              </div>
            </div>
            <div className="maskEditorCanvasWrap">
              <ZoomPane className="maskEditorZoomPane" resetKey={`${maskEditorTarget.maskUrl}-${resultVersion}`}>
                <img ref={maskEditorImageRef} className="hiddenLabelMap" crossOrigin="anonymous" src={assetUrl(maskEditorTarget.maskUrl)} alt="" onLoad={drawMaskEditor} />
                {maskEditorSourceImage && (
                  <img
                    ref={maskEditorSourceImageRef}
                    className="hiddenLabelMap"
                    crossOrigin="anonymous"
                    src={assetUrl(maskEditorSourceImage.url)}
                    alt=""
                    onLoad={drawMaskEditor}
                  />
                )}
                <canvas
                  ref={maskEditorCanvasRef}
                  onPointerDown={startMaskStroke}
                  onPointerMove={moveMaskStroke}
                  onPointerUp={finishMaskStroke}
                  onPointerCancel={cancelMaskStroke}
                  onLostPointerCapture={cancelMaskStroke}
                />
              </ZoomPane>
            </div>
            <div className="modalFooter">
              <span>Левая кнопка рисует. Правой перемещайте изображение, колесом меняйте масштаб. Переключатель «Кадр + маска» показывает выбранный выровненный кадр под границами.</span>
              <button type="button" disabled={!maskEditorStrokes.length || busy} onClick={saveMaskEdits}><Save size={16} /> Сохранить отдельным этапом</button>
            </div>
          </div>
        </div>
      )}
      {showManualEditor && activeResult?.grain_map_url && (
        <div className="modalBackdrop">
          <div className="modal manualModal">
            <div className="modalHeader">
              <h2>Ручное объединение зёрен</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowManualEditor(false)}>
                <X size={18} />
              </button>
            </div>
            <div className="manualLayout">
              <div className="manualImageGrid">
                <section className="manualImagePanel">
                  <div className="manualPanelHeader">
                    <h3>Карта зёрен</h3>
                  </div>
                  <div className="manualCanvasWrap">
                    <ZoomPane className="manualZoomPane" resetKey={`${activeResult.grain_map_url}-${resultVersion}`}>
                      <img
                        ref={manualMapImageRef}
                        className="hiddenLabelMap"
                        crossOrigin="anonymous"
                        src={assetUrl(activeResult.grain_map_url)}
                        alt=""
                        onLoad={drawManualCanvas}
                      />
                      <canvas ref={manualCanvasRef} onClick={toggleManualGrain} />
                    </ZoomPane>
                  </div>
                </section>

                <section className="manualImagePanel">
                  <div className="manualPanelHeader">
                    <h3>Исходное изображение</h3>
                    {manualSourceImages.length > 1 && (
                      <div className="manualPager">
                        <button
                          type="button"
                          className="iconButton"
                          title="Предыдущее изображение"
                          aria-label="Предыдущее изображение"
                          onClick={() => stepManualSource(-1)}
                        >
                          <ChevronLeft size={18} />
                        </button>
                        <span>{manualSourceImage?.label}</span>
                        <button
                          type="button"
                          className="iconButton"
                          title="Следующее изображение"
                          aria-label="Следующее изображение"
                          onClick={() => stepManualSource(1)}
                        >
                          <ChevronRight size={18} />
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="manualSourceWrap">
                    {manualSourceImage && (
                      <ZoomPane className="manualZoomPane" resetKey={`${manualSourceImage.url}-${resultVersion}`}>
                        <img src={assetUrl(manualSourceImage.url)} alt={`Исходное изображение ${manualSourceImage.index + 1}`} />
                      </ZoomPane>
                    )}
                  </div>
                </section>
              </div>

              <aside className="tuningFields">
                <button type="button" className="secondaryButton" onClick={() => setShowOriginalPreview(true)}>
                  <Eye size={16} />
                  Показать исходное
                </button>
                <p>Выбрано зёрен: {manualSelection.length}</p>
                <div className="selectedGrains">
                  {manualSelection.map((item) => <span key={item.id}>#{item.id}</span>)}
                </div>
                <button type="button" disabled={manualSelection.length < 2 || busy} onClick={applyManualMerge}>
                  Объединить и сохранить
                </button>
              </aside>
            </div>
          </div>
        </div>
      )}

      {showOriginalPreview && activeResult?.prepared_image_url && (
        <div className="modalBackdrop">
          <div className="modal">
            <div className="modalHeader">
              <h2>Исходное изображение</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowOriginalPreview(false)}>
                <X size={18} />
              </button>
            </div>
            <figure>
              <ZoomPane className="modalImageZoomPane" resetKey={`${activeResult.prepared_image_url}-${resultVersion}`}>
                <img src={assetUrl(activeResult.prepared_image_url)} alt="Original preview" />
              </ZoomPane>
            </figure>
          </div>
        </div>
      )}

      {showCompletionDialog && activeResult && (
        <div className="modalBackdrop">
          <div className="modal tuningModal">
            <div className="modalHeader">
              <h2>Геодезическое достраивание ECPN (A*)</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowCompletionDialog(false)}>
                <X size={18} />
              </button>
            </div>

            <div className="tuningLayout">
              <figure className="tuningPreview">
                <ZoomPane className="modalImageZoomPane" resetKey={`completion-${activeResult.overlay_url || activeResult.mask_url}-${resultVersion}`}>
                  <img src={assetUrl(activeResult.overlay_url || activeResult.mask_url)} alt="Completion preview" />
                </ZoomPane>
                <figcaption>Текущее наложение маски</figcaption>
              </figure>
              <section className="tuningFields">
                <p className="fieldHint">A* ищет путь по слабому следу полной карты ECPN, учитывает направление концов и запрещает пересечение уже достроенных линий.</p>
                <div className="fieldGrid">
                  <label className="field">
                    <span>Сильный ответ ECPN</span>
                    <input value={completionSettings.strongThreshold} onChange={(event) => updateCompletionSetting('strongThreshold', event.target.value)} type="number" min={boundedNumber(completionSettings.weakThreshold, 0.05, 0.05, 0.95)} max="0.99" step="0.01" />
                  </label>
                  <label className="field">
                    <span>Слабый след ECPN</span>
                    <input value={completionSettings.weakThreshold} onChange={(event) => updateCompletionSetting('weakThreshold', event.target.value)} type="number" min="0.01" max={boundedNumber(completionSettings.strongThreshold, 0.95, 0.05, 0.99)} step="0.01" />
                  </label>
                </div>
                <div className="fieldGrid">
                  <label className="field">
                    <span>Допустимое отклонение пути, ×</span>
                    <input value={completionSettings.maxPathStretch} onChange={(event) => updateCompletionSetting('maxPathStretch', event.target.value)} type="number" min="1" max="5" step="0.1" />
                  </label>
                  <label className="field">
                    <span>Макс. разрыв, px</span>
                    <input value={completionSettings.maxGapDistance} onChange={(event) => updateCompletionSetting('maxGapDistance', event.target.value)} type="number" min="2" max="240" step="1" />
                  </label>
                </div>
                <label className="field">
                  <span>Штраф за поворот</span>
                  <input value={completionSettings.turnPenalty} onChange={(event) => updateCompletionSetting('turnPenalty', event.target.value)} type="number" min="0" max="5" step="0.05" />
                </label>
                <h3>Резервное соединение прямыми</h3>
                <label className="field">
                  <span>Длина участка для оценки направления, px</span>
                  <input value={completionSettings.directionalLength} onChange={(event) => updateCompletionSetting('directionalLength', event.target.value)} type="number" min="5" max="121" step="2" />
                </label>
                <label className="field">
                  <span>Соединять концы до, px</span>
                  <input value={completionSettings.endpointBridgeDistance} onChange={(event) => updateCompletionSetting('endpointBridgeDistance', event.target.value)} type="number" min="0" max="140" step="1" />
                </label>
                <label className="field">
                  <span>Soft-closing отключён (границы не сглаживаются)</span>
                  <input value={completionSettings.softCloseMaxSize} type="number" disabled />
                </label>
                <label className="field">
                  <span>Толщина только новых прямых линий, px</span>
                  <input value={completionSettings.thicknessPx} onChange={(event) => updateCompletionSetting('thicknessPx', event.target.value)} type="number" min="1" max="6" step="1" />
                </label>
              </section>
            </div>

            <div className="modalFooter">
              <span>Исходные границы не стираются; новые линии идут по карте силы ECPN.</span>
              <button type="button" onClick={() => { setShowCompletionDialog(false); applyPipelineStep('complete'); }} disabled={busy}>
                Достроить по карте ECPN
              </button>
            </div>
          </div>
        </div>
      )}

      {showCrackDialog && activeResult && (
        <div className="modalBackdrop">
          <div className="modal tuningModal">
            <div className="modalHeader">
              <h2>Удаление трещин</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowCrackDialog(false)}>
                <X size={18} />
              </button>
            </div>

            <div className="tuningLayout">
              <figure className="tuningPreview">
                <ZoomPane className="modalImageZoomPane" resetKey={`cracks-${activeResult.overlay_url || activeResult.mask_url}-${resultVersion}`}>
                  <img src={assetUrl(activeResult.overlay_url || activeResult.mask_url)} alt="Crack cleanup preview" />
                </ZoomPane>
                <figcaption>Текущее наложение маски</figcaption>
              </figure>
              <section className="tuningFields">
                <label className="checkboxLine">
                  <input
                    type="checkbox"
                    checked={removeCracksEnabled}
                    onChange={(event) => setRemoveCracksEnabled(event.target.checked)}
                  />
                  <span>Удалять трещины</span>
                </label>
                <label className="field">
                  <span>Порог похожести цвета LAB</span>
                  <input value={crackSettings.colorThreshold} onChange={(event) => updateCrackSetting('colorThreshold', event.target.value)} type="number" min="0" max="80" step="1" />
                </label>
              </section>
            </div>

            <div className="modalFooter">
              <span>Пересчёт без повторной ECPN-сегментации</span>
              <button type="button" onClick={() => applyPostprocessSettings(selectedVariantId)} disabled={busy}>
                Применить
              </button>
            </div>
          </div>
        </div>
      )}

      {showFragmentsDialog && frameExports && (
        <div className="modalBackdrop">
          <div className="modal fragmentsModal">
            <div className="modalHeader">
              <h2>Фрагменты видео</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowFragmentsDialog(false)}>
                <X size={18} />
              </button>
            </div>

            <section className="fragmentSection">
              <h3>Выровненный общий фрагмент</h3>
              <div className="fragmentGrid">
                {frameExports.prepared_fragment_urls?.map((url, index) => (
                  <figure key={`aligned-${url}`}>
                    <ZoomPane className="fragmentZoomPane" resetKey={url}>
                      <img src={`${API_URL}${url}`} alt={`Aligned fragment ${index + 1}`} />
                    </ZoomPane>
                    <figcaption>Кадр {index + 1}</figcaption>
                  </figure>
                ))}
              </div>
            </section>

            <section className="fragmentSection">
              <h3>Исходные кадры из видео</h3>
              <div className="fragmentGrid">
                {frameExports.original_frame_urls?.map((url, index) => (
                  <figure key={`original-${url}`}>
                    <ZoomPane className="fragmentZoomPane" resetKey={url}>
                      <img src={`${API_URL}${url}`} alt={`Original frame ${index + 1}`} />
                    </ZoomPane>
                    <figcaption>Кадр {index + 1}</figcaption>
                  </figure>
                ))}
              </div>
            </section>

            <section className="fragmentSection">
              <h3>Общий фрагмент в исходной ориентации</h3>
              <div className="fragmentGrid">
                {frameExports.original_orientation_common_fragment_urls?.map((url, index) => (
                  <figure key={`restored-${url}`}>
                    <ZoomPane className="fragmentZoomPane" resetKey={url}>
                      <img src={`${API_URL}${url}`} alt={`Original orientation fragment ${index + 1}`} />
                    </ZoomPane>
                    <figcaption>Кадр {index + 1}</figcaption>
                  </figure>
                ))}
              </div>
            </section>
          </div>
        </div>
      )}

      {showSettingsDialog && (
        <div className="modalBackdrop">
          <div className="modal settingsModal">
            <div className="modalHeader">
              <h2>Настройки</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowSettingsDialog(false)}>
                <X size={18} />
              </button>
            </div>

            <section className="uploadSection">
              <h3>Отображение</h3>
              <label className="field">
                <span>Изображений в ряд</span>
                <select value={imagesPerRow} onChange={(event) => setImagesPerRow(Number(event.target.value))}>
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={3}>3</option>
                  <option value={4}>4</option>
                </select>
              </label>
            </section>

            <section className="uploadSection">
              <h3>Постобработка</h3>
              <label className="field">
                <span>Метод скелетонизации</span>
                <select value={thinningSettings.method} onChange={(event) => updateThinningSetting('method', event.target.value)}>
                  <option value="zhang_suen">Zhang–Suen — сбалансированный</option>
                  <option value="guo_hall">Guo–Hall — лучше для диагоналей</option>
                  <option value="morphological">Морфологический — агрессивный</option>
                </select>
              </label>
              <label className="field">
                <span>Удалять шумовые компоненты меньше, px</span>
                <input value={thinningSettings.cleanupMinArea} onChange={(event) => updateThinningSetting('cleanupMinArea', event.target.value)} type="number" min="0" max="10000" step="1" />
              </label>
              <label className="field">
                <span>Макс. длина удаляемой ветви, px</span>
                <input
                  value={pruneSettings.maxBranchLength}
                  onChange={(event) => updatePruneSetting('maxBranchLength', event.target.value)}
                  type="number"
                  min="1"
                  max="10000"
                  step="1"
                />
                <small>После удаления ветвей автоматически применяется минимальный эквивалентный диаметр, указанный выше.</small>
              </label>
              <label className="field">
                <span>Длина направленного достраивания, px</span>
                <input
                  value={completionSettings.directionalLength}
                  onChange={(event) => updateCompletionSetting('directionalLength', event.target.value)}
                  type="number"
                  min="5"
                  max="121"
                  step="2"
                />
              </label>
              <label className="field">
                <span>Соединять концы до, px</span>
                <input
                  value={completionSettings.endpointBridgeDistance}
                  onChange={(event) => updateCompletionSetting('endpointBridgeDistance', event.target.value)}
                  type="number"
                  min="0"
                  max="140"
                  step="1"
                />
              </label>
            </section>

            <section className="uploadSection">
              <h3>Графовая карта зёрен (RAG)</h3>
              <p className="fieldHint">Слабые технические разделители удаляются, а сильные границы ECPN сохраняются.</p>
              <div className="fieldGrid">
                <label className="field">
                  <span>Объединять слабее</span>
                  <input value={grainGraphSettings.mergeThreshold} onChange={(event) => updateGrainGraphSetting('mergeThreshold', event.target.value)} type="number" min="0" max="1" step="0.01" />
                </label>
                <label className="field">
                  <span>Шаг технических маркеров, px</span>
                  <input value={grainGraphSettings.seedSpacingPx} onChange={(event) => updateGrainGraphSetting('seedSpacingPx', event.target.value)} type="number" min="5" max="96" step="1" />
                </label>
              </div>
              <label className="field">
                <span>Порог сильной границы</span>
                <input value={grainGraphSettings.boundaryThreshold} onChange={(event) => updateGrainGraphSetting('boundaryThreshold', event.target.value)} type="number" min="0.05" max="0.95" step="0.01" />
              </label>
            </section>

            <section className="uploadSection">
              <h3>Пороги предупреждений контроля качества</h3>
              <div className="fieldGrid">
                <label className="field">
                  <span>Мин. плотность границ, %</span>
                  <input
                    value={qualitySettings.minBoundaryDensityPct}
                    onChange={(event) => updateQualitySetting('minBoundaryDensityPct', event.target.value)}
                    type="number"
                    min="0"
                    max="25"
                    step="0.05"
                  />
                </label>
                <label className="field">
                  <span>Макс. плотность границ, %</span>
                  <input
                    value={qualitySettings.maxBoundaryDensityPct}
                    onChange={(event) => updateQualitySetting('maxBoundaryDensityPct', event.target.value)}
                    type="number"
                    min="0.1"
                    max="80"
                    step="0.5"
                  />
                </label>
              </div>
              <label className="field">
                <span>Макс. изменение за шаг, %</span>
                <input
                  value={qualitySettings.maxStepChangePct}
                  onChange={(event) => updateQualitySetting('maxStepChangePct', event.target.value)}
                  type="number"
                  min="0"
                  max="100"
                  step="0.5"
                />
              </label>
              <div className="fieldGrid">
                <label className="field">
                  <span>Макс. открытых концов на Мп</span>
                  <input
                    value={qualitySettings.maxEndpointsPerMp}
                    onChange={(event) => updateQualitySetting('maxEndpointsPerMp', event.target.value)}
                    type="number"
                    min="0"
                    max="100000"
                    step="100"
                  />
                </label>
                <label className="field">
                  <span>Мин. зерен для расчета</span>
                  <input
                    value={qualitySettings.minGrainCount}
                    onChange={(event) => updateQualitySetting('minGrainCount', event.target.value)}
                    type="number"
                    min="1"
                    max="100000"
                    step="1"
                  />
                </label>
              </div>
            </section>

            <section className="uploadSection dangerSection">
              <h3>База данных</h3>
              <p>Удаляет месторождения, анализы и зерна из PostgreSQL. Файлы в outputs остаются на диске.</p>
              <button type="button" className="dangerButton" onClick={clearDatabaseFromSettings} disabled={busy}>
                Очистить БД
              </button>
            </section>

            <div className="modalFooter">
              <span>{imagesPerRow} в ряд</span>
              <button type="button" onClick={() => setShowSettingsDialog(false)}>
                Готово
              </button>
            </div>
          </div>
        </div>
      )}

      {showUploadDialog && (
        <div className="modalBackdrop">
          <div className="modal">
            <div className="modalHeader">
              <h2>Загрузить данные</h2>
              <button type="button" className="iconButton" title="Закрыть" aria-label="Закрыть окно" onClick={() => setShowUploadDialog(false)}>
                <X size={18} />
              </button>
            </div>

            <section className={`uploadSection ${dataMode === 'single' ? 'activeSection' : ''}`}>
              <h3>1. Одно фото</h3>
              <input
                type="file"
                accept="image/*"
                onChange={(event) => {
                  const nextFile = event.target.files?.[0] || null;
                  setSingleFile(nextFile);
                  setDataMode('single');
                  if (nextFile) setImagePreviewFromFile(nextFile);
                }}
              />
            </section>

            <section className={`uploadSection ${dataMode === 'multi' ? 'activeSection' : ''}`}>
              <h3>2. Несколько фото</h3>
              <input
                type="file"
                accept="image/*"
                multiple
                onChange={(event) => {
                  const nextFiles = Array.from(event.target.files || []);
                  setMultiFiles(nextFiles);
                  setDataMode('multi');
                  if (nextFiles.length) {
                    setUploadPreviewFromFiles(nextFiles);
                    setImagePreviewFromFile(nextFiles[0], true);
                  } else {
                    clearUploadPreviewUrls();
                  }
                }}
              />
              <label className="checkboxLine">
                <input
                  type="checkbox"
                  checked={hasSampleRotation}
                  onChange={(event) => setHasSampleRotation(event.target.checked)}
                />
                <span>Есть поворот шлифа</span>
                <span
                  className="hint"
                  title="Если шлиф поворачивается между снимками, программа повернет изображения обратно и обрежет самый большой общий фрагмент, который есть на всех фото."
                >
                  ?
                </span>
              </label>
              {hasSampleRotation && (
                <label className="field">
                  <span>Угол между фото, °</span>
                  <input value={multiAngleStepDeg} onChange={(e) => setMultiAngleStepDeg(e.target.value)} type="number" step="0.1" />
                </label>
              )}
            </section>

            <section className={`uploadSection ${dataMode === 'video' ? 'activeSection' : ''}`}>
              <h3>3. Видео</h3>
              <input
                type="file"
                accept="video/*"
                onChange={async (event) => {
                  const nextFile = event.target.files?.[0] || null;
                  setVideoFile(nextFile);
                  setDataMode('video');
                  if (nextFile) {
                    try {
                      await setVideoPreviewFromFile(nextFile);
                    } catch (err) {
                      setError('Не удалось открыть видео для предпросмотра.');
                    }
                  } else {
                    clearPreviousVideoUrl();
                    clearUploadPreviewUrls();
                  }
                }}
              />
              {videoPreviewUrl && (
                <div className="videoPreviewBlock">
                  <video ref={videoPlayerRef} className="videoPreview" src={videoPreviewUrl} controls muted />
                  <button type="button" className="secondaryButton" onClick={captureVideoFrameForCalibration}>
                    Использовать текущий кадр для линии
                  </button>
                </div>
              )}
              <label className="field">
                <span>Количество кадров для ECPN</span>
                <input value={videoFrameCount} onChange={(e) => setVideoFrameCount(e.target.value)} type="number" min="1" max="360" step="1" />
              </label>
              <p className="fieldHint">
                Для совмещения программа прослеживает движение по промежуточным кадрам видео, поэтому постоянный угол задавать не нужно. Можно выбрать до 360 кадров. Начиная с 7 кадров программа передаёт изображения в 21-канальную ECPN партиями строго по 7; последняя партия перекрывает предыдущую, чтобы использовать каждый выбранный кадр. Предпросмотр ограничен 24 кадрами и не влияет на фактическую обработку. Чем больше кадров выбрано, тем дольше работает ECPN: 360 кадров образуют до 52 партий.
              </p>
            </section>

            <section className="uploadSection activeSection">
              <h3>4. Автоматическое совмещение и нейросетевая сегментация</h3>
              <p className="fieldHint">
                Для нескольких фотографий программа сопоставляет общие особенности. Для видео она дополнительно прослеживает небольшие перемещения по промежуточным кадрам, восстанавливает полную траекторию вращения и корректирует её по первому и последнему кадру. Известный угол нужен только для серии отдельных фотографий.
              </p>
              {(dataMode === 'multi' || dataMode === 'video') && (
                <>
                  <label className="field">
                    <span>Как сохранить область после совмещения</span>
                    <select value={alignmentStrategy} onChange={(event) => setAlignmentStrategy(event.target.value)}>
                      <option value="union_tiles_with_valid_masks">Сохранить всю полезную область (рекомендуется)</option>
                      <option value="common_crop">Оставить только общую область всех кадров</option>
                      <option value="union_canvas">Сохранить всю область с пустыми краями</option>
                      <option value="none">Не совмещать кадры</option>
                    </select>
                  </label>
                  <p className="fieldHint">
                    «Вся полезная область» сохраняет максимум изображения, заполняет технические края данными соседних кадров и не разрешает модели рисовать границы за пределами реальных пикселей. «Общая область» надёжнее при плохом совмещении, но обрезает края. Отключайте совмещение только для независимых снимков разных участков.
                  </p>
                </>
              )}
              <div className="fieldGrid">
                <label className="field">
                  <span>Как объединять ответы ECPN</span>
                  <select value={segmentationStrategy} onChange={(event) => setSegmentationStrategy(event.target.value)}>
                    <option value="auto">Автоматически (рекомендуется)</option>
                    <option value="single">Обработать только первый кадр</option>
                    {(dataMode === 'multi' || dataMode === 'video') && (
                      <option value="max_merge">Обработать все кадры и объединить границы</option>
                    )}
                  </select>
                </label>
                <label className="field">
                  <span>Чувствительность ECPN</span>
                  <input
                    value={segmentationSensitivity}
                    onChange={(event) => setSegmentationSensitivity(event.target.value)}
                    type="number"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                  />
                </label>
              </div>
              <p className="fieldHint">
                «Автоматически» для одного изображения запускает ECPN один раз, а для серии обрабатывает каждый реальный кадр и объединяет найденные границы. Технические края повернутых кадров подавляются автоматически: рядом с краем влияние этого кадра плавно уменьшается, а в зоне перекрытия используются данные соседнего кадра. Реальные границы внутри кадров при этом сохраняются. «Только первый кадр» полезен для сравнения или быстрой проверки. Чувствительность 0,50 — сбалансированное значение: увеличение сохраняет больше слабых границ, но может добавить шум; уменьшение оставляет только наиболее сильные линии. Например, чувствительность 0,95 соответствует внутреннему порогу модели 0,05. OpenCV здесь не используется как сегментатор: при отказе ECPN анализ остановится и покажет понятную ошибку.
              </p>
            </section>

            {(dataMode === 'multi' || dataMode === 'video') && uploadPreviewItem && (
              <section className="uploadPreviewPanel">
                <div className="manualPanelHeader">
                  <h3>{dataMode === 'video' ? 'Кадры видео' : 'Загруженные изображения'}</h3>
                  <div className="manualPager">
                    <button
                      type="button"
                      className="iconButton"
                      title="Предыдущее изображение"
                      aria-label="Предыдущее изображение"
                      onClick={() => stepUploadPreview(-1)}
                      disabled={uploadPreviewItems.length < 2}
                    >
                      <ChevronLeft size={18} />
                    </button>
                    <span>{uploadPreviewItem.label}</span>
                    <button
                      type="button"
                      className="iconButton"
                      title="Следующее изображение"
                      aria-label="Следующее изображение"
                      onClick={() => stepUploadPreview(1)}
                      disabled={uploadPreviewItems.length < 2}
                    >
                      <ChevronRight size={18} />
                    </button>
                  </div>
                </div>
                <div className="uploadPreviewBody">
                  <ZoomPane className="uploadPreviewZoomPane" resetKey={`${uploadPreviewItem.url}-${uploadPreviewIndex}`}>
                    <img src={uploadPreviewItem.url} alt={uploadPreviewItem.title || `Предпросмотр ${uploadPreviewIndex + 1}`} />
                  </ZoomPane>
                </div>
                <button type="button" className="secondaryButton" onClick={useUploadPreviewForCalibration}>
                  Использовать для линии
                </button>
              </section>
            )}

            <div className="modalFooter">
              <span>{selectedDataLabel}</span>
              <button type="button" onClick={() => setShowUploadDialog(false)} disabled={!hasData()}>
                Готово
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
