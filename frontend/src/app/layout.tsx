import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { AuthProvider } from "@/components/auth-provider";
import { ThemeProvider } from "@/components/theme-provider";
import { VoicePreviewProvider } from "@/components/voice-preview-provider";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "AI Dub — Video Dubbing & PDF Narration Studio",
  description:
    "AI Video Dubbing & Split-Screen PDF Narration Studio with multi-speaker voices and instant playback.",
  icons: {
    icon: "/brand/ai-dub-logo.png",
    apple: "/brand/ai-dub-logo.png",
  },
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('ai_dub_theme');if(t!=='light'&&t!=='dark'){t='dark';}var r=document.documentElement;r.classList.remove('dark','light');r.classList.add(t);r.style.colorScheme=t;}catch(e){}})();`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full bg-[var(--canvas)] text-[var(--text-primary)] flex flex-col">
        <ThemeProvider>
          <AuthProvider>
            <VoicePreviewProvider>{children}</VoicePreviewProvider>
          </AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
