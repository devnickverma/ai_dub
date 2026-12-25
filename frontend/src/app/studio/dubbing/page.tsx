"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";

export default function DubbingRedirectPage() {
  const router = useRouter();
  useEffect(() => {
    router.replace("/studio/video");
  }, [router]);
  return null;
}
