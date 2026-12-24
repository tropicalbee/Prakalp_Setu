import {
  Trace, TraceCollapsible, TraceCollapsibleContent, TraceCollapsibleTrigger, TraceLine, TraceTitle,
} from '@/components/ui/trace';
import { fillTemplate } from '../i18n.js';

// Long translated steps wrap instead of being cut off.
const StepLines = ({ steps, running }) => (
  <Trace>
    {steps.map((step, index) => (
      <TraceLine key={index} status={running && index === steps.length - 1 ? 'running' : undefined}>
        <TraceTitle className="whitespace-normal!">{step}</TraceTitle>
      </TraceLine>
    ))}
  </Trace>
);

export const WorkingSteps = ({ steps }) => <StepLines steps={steps} running />;

export const FinishedSteps = ({ steps, t }) => {
  if (!steps || steps.length < 2) return null;
  return (
    <TraceCollapsible className="mb-2">
      <TraceCollapsibleTrigger className="min-h-10 text-sm">
        <span>{fillTemplate(t.checkedSteps, { count: steps.length })}</span>
      </TraceCollapsibleTrigger>
      <TraceCollapsibleContent>
        <StepLines steps={steps} />
      </TraceCollapsibleContent>
    </TraceCollapsible>
  );
};
