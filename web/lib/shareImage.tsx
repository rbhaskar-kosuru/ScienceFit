import { ImageResponse } from "next/og";
import { SITE_NAME } from "./site";

// The link-preview image: dumbbell logo, name and tagline on white. Built once at build time; no answers in it.

export const SHARE_ALT = "ScienceFit logo: answers from peer-reviewed research, with citations";
export const SHARE_SIZE = { width: 1200, height: 630 };

function Dumbbell() {
  return (
    <svg width="160" height="160" viewBox="0 0 24 24" fill="none" stroke="#F26522" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round">
      <path d="M2 12h2M20 12h2M7 7v10M17 7v10M4 9v6M20 9v6M7 12h10" />
      <rect x="5" y="6" width="3" height="12" rx="1" />
      <rect x="16" y="6" width="3" height="12" rx="1" />
    </svg>
  );
}

export function shareImage(): ImageResponse {
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", alignItems: "center",
        justifyContent: "center", background: "#ffffff", color: "#1f1f1f" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 28 }}>
          <Dumbbell />
          <div style={{ fontSize: 110, fontWeight: 700 }}>{SITE_NAME}</div>
        </div>
        <div style={{ fontSize: 40, color: "#5f5f5f", marginTop: 36 }}>
          Answers from peer-reviewed research, with citations
        </div>
      </div>
    ),
    SHARE_SIZE,
  );
}
