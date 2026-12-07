import type { ReactNode } from "react";
import { Logo } from "./Logo";

type Props = { sidebar?: ReactNode; children: ReactNode; footer: ReactNode };

/** Page layout. `sidebar` is the slot for a list of past chats (empty for now). */
export function AppShell({ sidebar, children, footer }: Props) {
  return (
    <div className="shell">
      {sidebar && <aside className="sidebar">{sidebar}</aside>}
      <div className="column">
        <header>
          <div className="brand"><Logo />ScienceFit</div>
        </header>
        <main>{children}</main>
        <footer>{footer}</footer>
      </div>
    </div>
  );
}
