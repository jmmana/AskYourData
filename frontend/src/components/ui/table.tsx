import * as React from "react";

/*
 * Primitivas de tabla. Por dentro son elementos nativos sin estilos propios:
 * cada tabla de la app aplica sus clases con `className`. Una migración futura
 * (p. ej. a WarUI) solo debe cambiar este archivo.
 */

function Table(props: React.ComponentProps<"table">) {
  return <table {...props} />;
}

function TableCaption(props: React.ComponentProps<"caption">) {
  return <caption {...props} />;
}

function TableHeader(props: React.ComponentProps<"thead">) {
  return <thead {...props} />;
}

function TableBody(props: React.ComponentProps<"tbody">) {
  return <tbody {...props} />;
}

function TableRow(props: React.ComponentProps<"tr">) {
  return <tr {...props} />;
}

function TableHead(props: React.ComponentProps<"th">) {
  return <th {...props} />;
}

function TableCell(props: React.ComponentProps<"td">) {
  return <td {...props} />;
}

export { Table, TableBody, TableCaption, TableCell, TableHead, TableHeader, TableRow };
