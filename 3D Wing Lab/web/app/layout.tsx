import type { Metadata } from 'next';
import SiteShell from '@/components/SiteShell';
import './globals.css';
export const metadata: Metadata = { title: 'Airfoil Lab — 3D Wing Research', description: 'Explore 3D wing geometry and low-speed aerodynamics with OpenAeroStruct and section machine learning.' };
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  // Browser extensions may add attributes to <html> before React hydrates.
  return <html lang="en" data-scroll-behavior="smooth" suppressHydrationWarning><body><SiteShell>{children}</SiteShell></body></html>;
}
