export function BrandBabyIcon({ className = "" }) {
  return (
    <svg className={className} viewBox="0 0 48 48" fill="none">
      <circle cx="24" cy="24" r="22" fill="url(#brandGrad)" opacity="0.16" />
      <path
        d="M36 22c0 7.18-5.37 13-12 13s-12-5.82-12-13c0-5.4 3.1-10.03 7.5-12 .55 2.1 2.35 3.6 4.5 3.6s3.95-1.5 4.5-3.6c4.4 1.97 7.5 6.6 7.5 12Z"
        fill="#fff"
        stroke="#7c5dfa"
        strokeWidth="2.4"
      />
      <path d="M22.5 10.5c0-2.1 1.6-3.5 3.6-3.2 1.1.15 2 1.1 2.2 2.2" stroke="#7c5dfa" strokeWidth="2.2" strokeLinecap="round" />
      <path d="M18.2 22.5c.8 1.2 2.4 1.2 3.2 0M26.6 22.5c.8 1.2 2.4 1.2 3.2 0" stroke="#475569" strokeWidth="2" strokeLinecap="round" />
      <path d="M21.5 27.2c1.4 1.4 3.6 1.4 5 0" stroke="#7c5dfa" strokeWidth="2" strokeLinecap="round" />
      <circle cx="16.5" cy="25" r="1.6" fill="#fda4af" />
      <circle cx="31.5" cy="25" r="1.6" fill="#fda4af" />
      <defs>
        <linearGradient id="brandGrad" x1="4" y1="4" x2="44" y2="44">
          <stop stopColor="#7c5dfa" />
          <stop offset="1" stopColor="#38bdf8" />
        </linearGradient>
      </defs>
    </svg>
  );
}

export function SleepingBabyMoon() {
  return (
    <svg viewBox="0 0 180 120" fill="none" className="sidebar-illustration">
      <path
        d="M108 18c-22 3-39 22-39 45 0 25 20 45 45 45 14 0 27-6.5 35-16.8-4.5 1.4-9.3 2.1-14.3 2.1-24.8 0-45-20.1-45-45 0-11.5 4.3-22 11.4-30 .7-.8 1.6-1.5 2.4-2.2 1.6-.6 3.1.9 4.5 1.9Z"
        fill="#e9e4ff"
      />
      <ellipse cx="78" cy="89" rx="46" ry="12" fill="#e0e7ff" />
      <circle cx="66" cy="64" r="17" fill="#fde6d8" stroke="#6d5dfc" strokeWidth="2" />
      <path d="M58 64c1.5 1.5 3.5 1.5 5 0M69 64c1.5 1.5 3.5 1.5 5 0" stroke="#475569" strokeWidth="1.8" strokeLinecap="round" />
      <path d="M64 70c1.4 1 3 1 4.2 0" stroke="#e11d48" strokeWidth="1.6" strokeLinecap="round" />
      <path d="M81 66c12-3 25 2 29 14H74c-2-7 1-12 7-14Z" fill="#c4b5fd" stroke="#6d5dfc" strokeWidth="1.8" />
      <path d="M126 26l2.5 5 5.5.8-4 3.8 1 5.4-5-2.6-5 2.6 1-5.4-4-3.8 5.5-.8 2.5-5Z" fill="#fbbf24" />
      <circle cx="42" cy="40" r="3" fill="#c4b5fd" />
      <circle cx="144" cy="54" r="2.5" fill="#fde68a" />
    </svg>
  );
}

export function BabyFaceState({ state = "idle", color = "#22c55e" }) {
  const isNeutral = state === "idle" || state === "rejected";
  const isCalm = state === "calm" || state === "other";
  return (
    <svg viewBox="0 0 64 64" fill="none" className="state-face-svg">
      <circle cx="32" cy="34" r="20" fill="#ffffff" stroke="#312e81" strokeWidth="2.4" />
      <path d="M32 14c-3-4 1-8 5-6" stroke="#312e81" strokeWidth="2.4" strokeLinecap="round" />
      <circle cx="11" cy="34" r="3.5" fill="#ffffff" stroke="#312e81" strokeWidth="2.2" />
      <circle cx="53" cy="34" r="3.5" fill="#ffffff" stroke="#312e81" strokeWidth="2.2" />
      {isNeutral ? (
        <>
          <circle cx="25.5" cy="32" r="1.6" fill="#312e81" />
          <circle cx="38.5" cy="32" r="1.6" fill="#312e81" />
          <path d="M27 40.5h10" stroke="#475569" strokeWidth="2.2" strokeLinecap="round" />
        </>
      ) : isCalm ? (
        <>
          <path d="M23 32c1.2-1.8 3.6-1.8 4.8 0M36.2 32c1.2-1.8 3.6-1.8 4.8 0" stroke="#312e81" strokeWidth="2.2" strokeLinecap="round" />
          <path d="M27 40c2.6 2.8 7.4 2.8 10 0" stroke="#312e81" strokeWidth="2.2" strokeLinecap="round" />
        </>
      ) : (
        <>
          <path d="M22 31l5 2M42 31l-5 2" stroke="#312e81" strokeWidth="2.2" strokeLinecap="round" />
          <ellipse cx="32" cy="41.5" rx="4.5" ry="3.5" fill={color} opacity="0.85" stroke="#312e81" strokeWidth="1.8" />
        </>
      )}
      <circle cx="21" cy="37" r="2.2" fill="#fda4af" opacity="0.7" />
      <circle cx="43" cy="37" r="2.2" fill="#fda4af" opacity="0.7" />
    </svg>
  );
}

export function NavIcon({ name }) {
  switch (name) {
    case "dashboard":
      return (
        <svg viewBox="0 0 24 24" fill="currentColor" width="18" height="18">
          <path d="M12 3 3 10.5V20a1 1 0 0 0 1 1h5v-6h6v6h5a1 1 0 0 0 1-1v-9.5L12 3Z" />
        </svg>
      );
    case "analysis":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" width="18" height="18">
          <path d="M4 20V12M10 20V4M16 20v-7M22 20v-4" strokeLinecap="round" />
        </svg>
      );
    case "history":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" width="18" height="18">
          <circle cx="12" cy="12" r="9" />
          <path d="M12 7v5l3 2" strokeLinecap="round" />
        </svg>
      );
    case "reports":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" width="18" height="18">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <path d="M14 2v6h6M8 13h8M8 17h6" strokeLinecap="round" />
        </svg>
      );
    case "developer":
      return (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" width="18" height="18">
          <path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    default:
      return null;
  }
}

export function MicIcon({ size = 18 }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" width={size} height={size}>
      <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
      <path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v3" strokeLinecap="round" />
    </svg>
  );
}

export function BottleIcon({ color = "#f97316", size = 24 }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="2" width={size} height={size}>
      <path d="M10 2h4v3l2 2v13a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2V7l2-2V2Z" />
      <path d="M9 11h4M9 15h3" strokeLinecap="round" />
    </svg>
  );
}
