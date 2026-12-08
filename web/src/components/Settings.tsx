import { Clapperboard, Dices, Lock, RotateCcw, SlidersHorizontal } from "lucide-react";
import { Segmented, Slider, Switch } from "./ui";

export interface Params {
  numStep: number;
  guidance: number;
  speed: number;
  normalize: boolean;
  /** stretch (>1) or shrink (<1) the silences between sentences and paragraphs */
  pauseScale: number;
  /** reuse the same seed so a part re-generates with the same delivery */
  lockTake: boolean;
  seed: number;
  /** generate each chunk N times and keep the one that sounds most like the reference */
  takes: number;
}

export const DEFAULT_PARAMS: Params = {
  numStep: 32, guidance: 2.0, speed: 1.0, normalize: true, pauseScale: 1.0, lockTake: false, seed: 1234, takes: 1,
};

/** Calm, consistent delivery for course narration: more steps, slightly slower, longer pauses,
 * and a fixed seed so every part sounds like the same session. */
export const COURSE_PARAMS: Params = {
  numStep: 48, guidance: 2.0, speed: 0.95, normalize: true, pauseScale: 1.3, lockTake: true, seed: 1234, takes: 3,
};

const newSeed = () => Math.floor(Math.random() * 1_000_000);

type Preset = "fast" | "balanced" | "best" | "custom";
const PRESETS: Record<Exclude<Preset, "custom">, number> = { fast: 16, balanced: 32, best: 64 };

export default function Settings({ value, onChange }: { value: Params; onChange: (p: Params) => void }) {
  const preset: Preset =
    (Object.entries(PRESETS).find(([, n]) => n === value.numStep)?.[0] as Preset | undefined) ?? "custom";
  const set = (p: Partial<Params>) => onChange({ ...value, ...p });
  const isDefault = JSON.stringify(value) === JSON.stringify(DEFAULT_PARAMS);
  const isCourse = JSON.stringify(value) === JSON.stringify(COURSE_PARAMS);

  return (
    <div className="card">
      <div className="card-head">
        <h2>
          <SlidersHorizontal size={16} />
          الإعدادات
        </h2>
        <span className="grow" />
        <button className="link" onClick={() => onChange(DEFAULT_PARAMS)} disabled={isDefault} style={isDefault ? { opacity: 0.4 } : undefined}>
          <RotateCcw size={13} />
          الافتراضي
        </button>
      </div>
      <div className="side-body settings">
        <button type="button" className={`preset-card${isCourse ? " on" : ""}`} aria-pressed={isCourse}
          onClick={() => onChange(isCourse ? DEFAULT_PARAMS : COURSE_PARAMS)}>
          <Clapperboard size={18} />
          <span className="txt">
            <b>وضع سرد الكورسات</b>
            <small>جودة أعلى، إيقاع أهدى، وقفات أوضح، أداء ثابت، ومطابقة صوتك في كل جملة</small>
          </span>
        </button>
        <div>
          <div className="section-label">الجودة</div>
          <Segmented
            full
            size="sm"
            label="الجودة"
            value={preset}
            onChange={(p) => p !== "custom" && set({ numStep: PRESETS[p] })}
            options={[
              { value: "fast", label: "سريع" },
              { value: "balanced", label: "متوازن" },
              { value: "best", label: "أعلى جودة" },
            ]}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>خطوات التوليد</span>
            <code>num_step</code>
            <output>{value.numStep}</output>
          </div>
          <Slider label="خطوات التوليد" min={8} max={64} step={1} value={value.numStep} onChange={(v) => set({ numStep: v })} />
          <div className="slider-hint">
            <span>أسرع</span>
            <span>أنضف</span>
          </div>
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>قوة الالتزام بالنص</span>
            <code>guidance</code>
            <output>{value.guidance.toFixed(1)}</output>
          </div>
          <Slider label="قوة الالتزام بالنص" min={1} max={4} step={0.1} value={value.guidance} onChange={(v) => set({ guidance: v })} />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>السرعة</span>
            <code>speed</code>
            <output>{value.speed.toFixed(2)}×</output>
          </div>
          <Slider label="السرعة" min={0.6} max={1.6} step={0.05} value={value.speed} onChange={(v) => set({ speed: v })} />
          <div className="slider-hint">
            <span>أبطأ</span>
            <span>أسرع</span>
          </div>
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>طول الوقفات</span>
            <code>pauses</code>
            <output>{value.pauseScale.toFixed(2)}×</output>
          </div>
          <Slider label="طول الوقفات" min={0.5} max={2} step={0.05} value={value.pauseScale} onChange={(v) => set({ pauseScale: v })} />
          <div className="slider-hint">
            <span>متلاحق</span>
            <span>هادي</span>
          </div>
        </div>

        <div>
          <div className="section-label">مطابقة الصوت المرجعي</div>
          <Segmented
            full
            size="sm"
            label="مطابقة الصوت المرجعي"
            value={String(value.takes) as "1" | "2" | "3"}
            onChange={(v) => set({ takes: Number(v) })}
            options={[
              { value: "1", label: "عادي" },
              { value: "2", label: "أدق" },
              { value: "3", label: "الأدق" },
            ]}
          />
          <p className="hint">بيولّد كل جملة أكتر من مرة ويختار الأقرب لصوتك المرجعي. أبطأ، بس بيمنع أي صوت غريب.</p>
        </div>

        <div
          className="switch-row"
          onClick={(e) => !(e.target as Element).closest(".switch, .seed") && set({ lockTake: !value.lockTake })}
        >
          <span className="txt">
            <b><Lock size={12} /> ثبّت الأداء</b>
            <small>نفس النص يطلع بنفس الأداء كل مرة، مفيد لإعادة مقطع واحد</small>
          </span>
          <Switch label="ثبّت الأداء" checked={value.lockTake} onChange={(v) => set({ lockTake: v })} />
        </div>
        {value.lockTake && (
          <div className="seed">
            <label>
              <span>رقم الأداء</span>
              <input type="number" min={0} max={999999} value={value.seed} dir="ltr"
                onChange={(e) => set({ seed: Math.max(0, Math.min(999999, Math.round(Number(e.target.value) || 0))) })} />
            </label>
            <button type="button" className="btn btn-sm" onClick={() => set({ seed: newSeed() })} title="جرّب أداء تاني">
              <Dices size={15} /> أداء تاني
            </button>
          </div>
        )}

        <div
          className="switch-row"
          onClick={(e) => !(e.target as Element).closest(".switch") && set({ normalize: !value.normalize })}
        >
          <span className="txt">
            <b>تطبيع النص</b>
            <small>يحوّل الأرقام والمواعيد والإيميلات لكلام</small>
          </span>
          <Switch label="تطبيع النص" checked={value.normalize} onChange={(v) => set({ normalize: v })} />
        </div>
      </div>
    </div>
  );
}
