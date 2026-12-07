import { FormField } from "@/components/ui/field";
import { Input, Textarea } from "@/components/ui/input";
import type { CloudForm } from "./cloud-form";

type Problems = Partial<Record<keyof CloudForm, string>>;
type Setter = (field: keyof CloudForm) => (event: { target: { value: string } }) => void;

function Text({
  field,
  label,
  hint,
  form,
  problems,
  set,
  placeholder,
  numeric,
}: {
  field: keyof CloudForm;
  label: string;
  hint: string;
  form: CloudForm;
  problems: Problems;
  set: Setter;
  placeholder?: string;
  numeric?: boolean;
}) {
  return (
    <FormField label={label} hint={problems[field] ?? hint}>
      {(id) => (
        <Input
          id={id}
          aria-label={label}
          aria-invalid={problems[field] !== undefined}
          inputMode={numeric ? "decimal" : undefined}
          placeholder={placeholder}
          value={form[field]}
          onChange={set(field)}
        />
      )}
    </FormField>
  );
}

export function CloudFields({
  form,
  problems,
  set,
}: {
  form: CloudForm;
  problems: Problems;
  set: Setter;
}) {
  const common = { form, problems, set };
  return (
    <>
      <p className="text-muted">
        GPU instances a provider plugin starts when runs wait for this target, and stops when it is
        idle. Credentials stay in the control plane's environment, such as LAMBDA_API_KEY.
      </p>
      <Text
        {...common}
        field="provider"
        label="Provider"
        hint="A provider plugin installed with the control plane."
      />
      <FormField
        label="Provider options"
        hint={problems.options ?? "JSON, as the provider documents it. No secrets."}
      >
        {(id) => (
          <Textarea
            id={id}
            aria-label="Provider options"
            aria-invalid={problems.options !== undefined}
            rows={4}
            className="font-mono text-xs"
            placeholder={'{"region": "us-east-1", "instance_type": "gpu_1x_a100"}'}
            value={form.options}
            onChange={set("options")}
          />
        )}
      </FormField>
      <div className="grid grid-cols-2 gap-3">
        <Text
          {...common}
          field="maxHourlyPrice"
          label="Price limit per hour"
          hint="US dollars; pricier instances stop at once."
          numeric
        />
        <Text
          {...common}
          field="maxHoursPerMonth"
          label="Instance hours per month"
          hint="Runs wait once they are used."
          numeric
        />
      </div>
      <Text
        {...common}
        field="idleMinutes"
        label="Stop after idle minutes"
        hint="Files on the instance are deleted when it stops."
        numeric
      />
      <details className="rounded-md border border-line px-3 py-2">
        <summary className="cursor-pointer text-xs font-medium text-muted">Advanced</summary>
        <div className="mt-3 space-y-4">
          <Text
            {...common}
            field="workDir"
            label="Work folder"
            hint="Put it on a persistent file system of the provider to keep run files."
          />
          <Text
            {...common}
            field="user"
            label="User"
            hint="Login name on the instances; empty uses the provider's."
          />
          <Text
            {...common}
            field="python"
            label="Existing Python"
            hint="An interpreter in the image with nebulith[agent]. Empty creates an environment."
          />
          <div className="grid grid-cols-2 gap-3">
            <Text
              {...common}
              field="maxRuns"
              label="Concurrent runs"
              hint="Runs on the instance at once."
              numeric
            />
            <Text
              {...common}
              field="bootMinutes"
              label="Start timeout minutes"
              hint="Slower instances are replaced."
              numeric
            />
          </div>
        </div>
      </details>
    </>
  );
}
