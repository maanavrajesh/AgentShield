import Link from "next/link";

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/audit-events", label: "Audit Events" },
  { href: "/policy-decisions", label: "Policy Decisions" },
  { href: "/integrity", label: "Integrity Verification" },
];

export function Navigation() {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <Link href="/" className="brand" aria-label="AgentShield overview">
          <span className="brand-mark">AS</span>
          <span>
            <strong>AgentShield</strong>
            <small>Security Gateway</small>
          </span>
        </Link>
        <nav className="nav-links" aria-label="Dashboard navigation">
          {NAV_ITEMS.map((item) => (
            <Link key={item.href} href={item.href}>
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
