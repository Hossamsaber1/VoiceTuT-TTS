import { AnimatePresence, motion } from "framer-motion";
import { Github, Moon, Sun } from "lucide-react";
import type { ReactNode } from "react";
import type { Info } from "../api";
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
}) {
  const engine = offline ? "off" : !info ? "wait" : busy ? "live" : "ready";
  const lamp = { off: "السيرفر مش متصل", wait: "بيحمّل الموديل…", live: "بيولّد دلوقتي", ready: "جاهز للتسجيل" }[engine];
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
