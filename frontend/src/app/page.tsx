import { LandingGate } from "@/components/landing/landing-gate";
import { LandingNavbar } from "@/components/landing/landing-navbar";
import { HeroStudioPreview } from "@/components/landing/hero-studio-preview";
import { PipelineAndBento } from "@/components/landing/pipeline-and-bento";
import { VoiceRosterAndFaq } from "@/components/landing/voice-roster-and-faq";

export default function LandingPage() {
  return (
    <LandingGate>
      <div className="min-h-screen bg-[var(--canvas)] text-[var(--text-primary)] flex flex-col">
        <LandingNavbar />
        <main className="flex-1">
          <HeroStudioPreview />
          <PipelineAndBento />
          <VoiceRosterAndFaq />
        </main>
      </div>
    </LandingGate>
  );
}
