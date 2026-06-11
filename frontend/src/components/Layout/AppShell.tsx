import type { ReactNode } from "react";
import type { PageKey } from "../../App";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";

type Props = {
  pages: PageKey[];
  activePage: PageKey;
  onPageChange: (page: PageKey) => void;
  children: ReactNode;
};

export function AppShell({ pages, activePage, onPageChange, children }: Props) {
  return (
    <div className="min-h-screen px-4 py-5 md:px-7">
      <div className="mx-auto grid max-w-[1500px] gap-5 lg:grid-cols-[260px_1fr]">
        <Sidebar pages={pages} activePage={activePage} onPageChange={onPageChange} />
        <main className="min-w-0">
          <Header />
          {children}
        </main>
      </div>
    </div>
  );
}
