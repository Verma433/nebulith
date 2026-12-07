import { ShieldAlert } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import type { Path } from "@/lib/spec/paths";

export interface CodeConsent {
  path: Path;
  title: string;
  risk: string;
  subject: string;
}

const CONSENTS: Record<string, Omit<CodeConsent, "path" | "subject">> = {
  "model.trust_remote_code": {
    title: "Run code from the model repository?",
    risk: "The model's repository contains Python files that run on the compute target with your permissions when the model or tokenizer loads. They can read and change your files, use the network and access credentials.",
  },
  "model.hub_kernels": {
    title: "Download and run compiled kernels?",
    risk: "Compute kernels are downloaded from the Hugging Face Hub and executed as native code on the compute target. They run with your permissions and are not reviewed by Nebulith.",
  },
};

export function consentFor(path: Path, subject: string): CodeConsent | null {
  const consent = CONSENTS[path.join(".")];
  return consent ? { ...consent, path, subject } : null;
}

export function ConfirmCode({
  consent,
  onConfirm,
  onClose,
}: {
  consent: CodeConsent | null;
  onConfirm: (consent: CodeConsent) => void;
  onClose: () => void;
}) {
  return (
    <Dialog open={consent != null} onClose={onClose} title={consent?.title ?? ""}>
      {consent && <Consent consent={consent} onConfirm={onConfirm} onClose={onClose} />}
    </Dialog>
  );
}

function Consent({
  consent,
  onConfirm,
  onClose,
}: {
  consent: CodeConsent;
  onConfirm: (consent: CodeConsent) => void;
  onClose: () => void;
}) {
  const [agreed, setAgreed] = useState(false);
  return (
    <div className="space-y-4">
      <Callout tone="warn" title={consent.subject}>
        {consent.risk}
      </Callout>
      <p className="text-sm text-muted">
        Enable this only for sources you trust, after reviewing their code. The setting is saved in
        this job spec and applies to every run made from it.
      </p>
      <label className="flex items-start gap-2 text-sm">
        <input
          type="checkbox"
          className="mt-1 accent-[var(--accent)]"
          checked={agreed}
          onChange={(event) => setAgreed(event.target.checked)}
        />
        <span>I trust {consent.subject} and have reviewed what it runs.</span>
      </label>
      <div className="flex justify-end gap-2 border-t border-line pt-3">
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="danger" disabled={!agreed} onClick={() => onConfirm(consent)}>
          <ShieldAlert />
          Enable
        </Button>
      </div>
    </div>
  );
}
