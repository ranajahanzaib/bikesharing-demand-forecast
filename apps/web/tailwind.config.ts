import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: "#080B12",
        surface: {
          primary: "#10151F",
          secondary: "#151C28",
        },
        border: "#263142",
        text: {
          primary: "#F1F5F9",
          secondary: "#94A3B8",
        },
        forecast: {
          observed: "#38BDF8",
          predicted: "#2DD4BF",
          uncertainty: "#818CF8",
          positive: "#34D399",
          negative: "#FB7185",
          warning: "#FBBF24",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
