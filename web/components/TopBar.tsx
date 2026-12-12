"use client";

import Link from "next/link";
import { GITHUB_URL } from "@/lib/site";
import { GitHubIcon, NewChatIcon } from "./icons";
import { Logo } from "./Logo";
import { SettingsMenu } from "./SettingsMenu";

type Props = { onNewChat?: () => void; onAboutPage?: boolean };

/**
 * Logo (and New chat in a started chat) on the left; About, GitHub and the gear on the right. No bar.
 * On /about there is no About link (desktop or gear menu); "Back to chat" sits next to the logo instead.
 */
export function TopBar({ onNewChat, onAboutPage = false }: Props) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <Link href="/" className="brand"><Logo />ScienceFit</Link>
        {onNewChat && (
          <button type="button" className="icon-btn" aria-label="New chat" title="New chat" onClick={onNewChat}>
            <NewChatIcon />
          </button>
        )}
        {onAboutPage && <Link href="/" className="toplink back-link">← Back to chat</Link>}
      </div>
      <nav className="topbar-right" aria-label="Site">
        {!onAboutPage && <Link href="/about" className="toplink desktop-only">About ScienceFit</Link>}
        <a href={GITHUB_URL} target="_blank" rel="noopener noreferrer" className="toplink desktop-only">
          <GitHubIcon />GitHub
        </a>
        <SettingsMenu showAbout={!onAboutPage} />
      </nav>
    </header>
  );
}
