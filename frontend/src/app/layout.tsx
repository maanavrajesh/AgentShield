import type { Metadata } from "next";

import { Navigation } from "@/components/navigation";
import "./globals.css";

export const metadata: Metadata = {
  title: "AgentShield Dashboard",
  description: "Security operations dashboard for AgentShield runtime decisions.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <Navigation />
        <main className="shell">{children}</main>
      </body>
    </html>
  );
}
