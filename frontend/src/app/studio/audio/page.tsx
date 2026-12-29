"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

export default function LegacyAudioRedirectPage() {
  const router = useRouter();
  useEffect(() => {
    router.replace("/studio/tts");
  }, [router]);
  return null;
}
