import * as React from "react";

export interface SelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectGroup {
  label: string;
  options: SelectOption[];
}

type SelectFieldProps = React.ComponentProps<"select"> & {
  /** Opciones planas; alternativa a pasar `<option>` como hijos. */
  options?: SelectOption[];
  /** Grupos de opciones (`<optgroup>`), tras las opciones planas. */
  groups?: SelectGroup[];
};

function renderOption(option: SelectOption) {
  return (
    <option key={option.value} value={option.value} disabled={option.disabled}>
      {option.label}
    </option>
  );
}

/**
 * Selector de lista. Por dentro es un `<select>` nativo: una migración futura
 * (p. ej. a WarUI) solo debe cambiar este archivo. Acepta todos los atributos
 * nativos (`value`, `onChange`, `disabled`, `id`, `className`, `aria-*`).
 */
function SelectField({ options, groups, children, ...props }: SelectFieldProps) {
  return (
    <select {...props}>
      {options?.map(renderOption)}
      {groups?.map((group) => (
        <optgroup key={group.label} label={group.label}>
          {group.options.map(renderOption)}
        </optgroup>
      ))}
      {children}
    </select>
  );
}

export { SelectField };
