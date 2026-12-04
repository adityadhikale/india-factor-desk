import type { ReactNode, Ref } from "react";
import type { FactorReport } from "../../api/types";
import { Icon } from "./icons";
import { SectionNav } from "./SectionNav";

export interface SidebarProps {
  ref?: Ref<HTMLElement>;
  /** The phone drawer is open (the close button shows). */
  open: boolean;
  /** The element that holds `<main>`, for the section navigation. */
  root: HTMLElement | null;
  report: FactorReport | undefined;
  onClose: () => void;
  onNavigate: () => void;
  /** Ticker search, range, factor data and the switches. */
  children: ReactNode;
}

/** The sidebar (design J.2): product mark, the controls, then the section navigation. */
export function Sidebar({ ref, open, root, report, onClose, onNavigate, children }: SidebarProps) {
  return (
    <aside ref={ref} className="sidebar" id="sidebar" aria-label="Controls and sections">
      <div className="side-scroll">
        {open ? (
          <div className="side-top">
            <span className="mark flex items-baseline gap-2" translate="no">
              <span className="font-crest text-[1.5rem] tracking-[0.16em] leading-none text-[var(--rail-cyan)]">CREST</span>
              <span className="text-[12px] font-semibold uppercase tracking-[0.18em] text-[var(--rail-2)]">Factor Desk</span>
            </span>
            <button type="button" className="drawer-close" onClick={onClose}>
              <Icon name="close" />
              <span className="vh">Close menu</span>
            </button>
          </div>
        ) : null}
        {children}
        <SectionNav root={root} report={report} onNavigate={onNavigate} />
      </div>
    </aside>
  );
}
