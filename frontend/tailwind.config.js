/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        cupGreen: "#00a86b",
        cupRed: "#ff3158",
        cupBlue: "#2f7cff",
        cupGold: "#ffd166",
        ink: "#08111f",
      },
      boxShadow: {
        glow: "0 0 32px rgba(47, 124, 255, 0.28)",
        redGlow: "0 0 28px rgba(255, 49, 88, 0.22)",
      },
    },
  },
  plugins: [],
};
