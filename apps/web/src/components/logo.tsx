export function LogoMark({ className = "size-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <defs>
        <radialGradient id="nebulith-mark" cx="38%" cy="32%" r="75%">
          <stop offset="0" stopColor="#d6c9ff" />
          <stop offset="0.5" stopColor="#7c4dff" />
          <stop offset="1" stopColor="#2e1f7a" />
        </radialGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill="url(#nebulith-mark)" />
      <path
        d="M9.5 22.5v-13l13 13v-13"
        fill="none"
        stroke="#fff"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="24.5" cy="7.5" r="1.4" fill="#fff" opacity="0.85" />
    </svg>
  );
}

export function Logo() {
  return (
    <span className="flex items-center gap-2.5">
      <LogoMark />
      <span className="text-[15px] font-semibold tracking-tight text-fg">Nebulith</span>
    </span>
  );
}
