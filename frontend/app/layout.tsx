import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "photofraudAI",
  description: "Прототип проверки фотодоказательств возврата",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ru">
      <body>{children}</body>
    </html>
  );
}
