import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Bikesharing Demand Forecast · Research & Intelligence Platform",
  description:
    "Production bicycle demand forecasting engine with rolling-origin evaluation and geospatial intelligence",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-background text-text-primary min-h-screen antialiased selection:bg-forecast-predicted/20 selection:text-forecast-predicted">
        {children}
      </body>
    </html>
  );
}
