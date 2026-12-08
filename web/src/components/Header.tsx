import { AnimatePresence, motion } from "framer-motion";
import { Github, Moon, Sun } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import type { Info, JobState, ServerStatus } from "../api";
import type { Theme } from "../hooks";

export interface NavItem<T extends string> {
  value: T;
  label: string;
  hint: string;
  icon: ReactNode;
}

/** The app's frame: brand, workspaces, and the on-air lamp that shows what the engine is doing. */
export function Sidebar<T extends string>({
  info,
  offline,
  theme,
  onTheme,
  items,
  value,
  onChange,
  busy,
  voice,
  preset,
  job,
  server,
  onCancel,
}: {
  info: Info | null;
  offline: boolean;
  theme: Theme;
  onTheme: () => void;
  items: NavItem<T>[];
  value: T;
  onChange: (v: T) => void;
  busy: boolean;
  voice: string;
  preset: string;
  job: JobState;
  server: ServerStatus | null;
  onCancel: () => void;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (job.phase === "idle") return;
    setNow(Date.now());
    const t = window.setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, [job.phase]);
  const othersBusy = job.phase === "idle" && !busy && !!server?.busy;
  const engine = offline ? "off" : !info ? "wait"
    : job.phase === "waiting" || othersBusy ? "queue"
    : busy || job.phase === "running" ? "live" : "ready";
  const lamp = {
    off: "السيرفر مش متصل", wait: "بيحمّل الموديل…", queue: "السيرفر مشغول بطلب تاني",
    live: job.phase === "running" ? "بيولّد الآن…" : "بيشتغل…", ready: "جاهز للتسجيل",
  }[engine];
  const elapsed = job.phase === "idle" ? 0 : Math.max(0, Math.floor((now - job.since) / 1000));
  const clock = `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}`;
  let queueLine = "";
  if (job.phase === "waiting") {
    const turn = job.position != null && job.position > 0 ? `دورك رقم ${job.position + 1}` : "مستني دوره";
    const eta = job.eta != null && job.eta > 0 ? `، حوالي ${Math.max(1, Math.round(job.eta - elapsed))} ثانية` : "";
    queueLine = turn + eta;
  }
  // step text + fraction: the server's own progress first, then /status, else just the clock
  const sj = server?.job;
  const fromStatus = sj && sj.chunks_total
    ? `جملة ${sj.chunk ?? 0} من ${sj.chunks_total}` + (sj.takes && sj.takes > 1 ? ` · محاولة ${sj.take ?? 1} من ${sj.takes}` : "")
    : null;
  const progress = job.phase === "running" ? job.progress : undefined;
  const stepText = progress?.desc ?? fromStatus;
  const fraction = progress?.fraction ?? (sj && sj.chunks_total ? Math.min(1, (Math.max(0, (sj.chunk ?? 1) - 1)) / sj.chunks_total) : null);
  const etaLeft = job.phase === "running" && sj?.eta_seconds != null && sj.eta_seconds > 0 ? Math.round(sj.eta_seconds) : null;
  const device = offline ? "offline" : !info ? "…" : info.mock ? "preview" : info.device;
  const next = theme === "dark" ? "light" : "dark";

  return (
    <aside className="rail" aria-label="التنقل">
      <a className="brand" href="./" aria-label="VoiceTut-TTS">
        <span className="brand-mark" aria-hidden>
          <i /><i /><i /><i />
        </span>
        <span className="wordmark">
          VoiceTut<span>TTS</span>
        </span>
      </a>

      <nav className="rail-nav" aria-label="أقسام البرنامج">
        {items.map((item) => (
          <button
            key={item.value}
            type="button"
            className="rail-link"
            aria-current={item.value === value ? "page" : undefined}
            onClick={() => onChange(item.value)}
          >
            {item.value === value && (
              <motion.span layoutId="rail-active" className="rail-active" transition={{ type: "spring", stiffness: 500, damping: 40 }} />
            )}
            {item.icon}
            <span className="rail-txt">
              <b>{item.label}</b>
              <small>{item.hint}</small>
            </span>
          </button>
        ))}
      </nav>

      <span className="grow" />

      <section className="on-air" data-s={engine} aria-live="polite">
        <div className="on-air-head">
          <span className="lamp" aria-hidden />
          <span className="on-air-label">{lamp}</span>
          {engine === "live" && (
            <span className="meter" aria-hidden>
              <i /><i /><i /><i /><i />
            </span>
          )}
        </div>
        {othersBusy && (
          <div className="on-air-job">
            <span>{server?.queue ? `في الدور ${server.queue} طلب` : "طلب من مكان تاني شغال دلوقتي"}</span>
          </div>
        )}
        {job.phase !== "idle" && (
          <div className="on-air-job">
            {job.phase === "running" && (stepText || fraction != null) && (
              <div className="job-step">
                {stepText && <span className="job-desc">{stepText}</span>}
                <span className={`job-bar${fraction == null ? " indeterminate" : ""}`} role="progressbar"
                  aria-valuemin={0} aria-valuemax={100} aria-valuenow={fraction == null ? undefined : Math.round(fraction * 100)}>
                  <i style={fraction == null ? undefined : { width: `${Math.round(fraction * 100)}%` }} />
                </span>
              </div>
            )}
            {job.phase === "running" && !stepText && fraction == null && (
              <span className="job-bar indeterminate" aria-hidden><i /></span>
            )}
            <div className="job-line">
              <span>{job.phase === "waiting" ? queueLine : "مدة التوليد"} <b className="num ltr">{clock}</b>
                {etaLeft != null && <> · فاضل حوالي <b className="num">{etaLeft}</b> ث</>}
                {fraction != null && job.phase === "running" && <> · <b className="num ltr">{Math.round(fraction * 100)}%</b></>}
              </span>
              {job.cancellable && <button type="button" className="link-btn danger" onClick={onCancel}>إلغاء</button>}
            </div>
          </div>
        )}
        <dl className="on-air-rows">
          <div>
            <dt>الصوت</dt>
            <dd>{voice || "—"}</dd>
          </div>
          <div>
            <dt>الإعداد</dt>
            <dd>{preset}</dd>
          </div>
          <div>
            <dt>الجهاز</dt>
            <dd className="ltr">{device}</dd>
          </div>
        </dl>
      </section>

      <div className="rail-foot">
        <span className="ltr rail-ver">v{info?.version ?? "—"}</span>
        <span className="grow" />
        <a
          className="icon-btn ghost"
          href="https://github.com/MohammedAly22/VoiceTuT-TTS"
          target="_blank"
          rel="noopener"
          title="GitHub"
          aria-label="GitHub"
        >
          <Github size={16} />
        </a>
        {/* the icon shows the mode you switch TO: sun in dark mode, moon in light mode */}
        <button
          className="icon-btn ghost theme-btn"
          onClick={onTheme}
          title={next === "light" ? "الوضع الفاتح" : "الوضع الغامق"}
          aria-label={next === "light" ? "التحويل للوضع الفاتح" : "التحويل للوضع الغامق"}
        >
          <AnimatePresence mode="wait" initial={false}>
            <motion.span
              key={theme}
              initial={{ rotate: -90, scale: 0.4, opacity: 0 }}
              animate={{ rotate: 0, scale: 1, opacity: 1 }}
              exit={{ rotate: 90, scale: 0.4, opacity: 0 }}
              transition={{ duration: 0.25 }}
              style={{ display: "grid" }}
            >
              {next === "light" ? <Sun size={16} /> : <Moon size={16} />}
            </motion.span>
          </AnimatePresence>
        </button>
      </div>
    </aside>
  );
}

export function PageHead({ title, lead, children }: { title: string; lead: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <h1>{title}</h1>
        <p>{lead}</p>
      </div>
      {children && <div className="page-head-actions">{children}</div>}
    </header>
  );
}
