(function () {
  let attempts = 0;
  const maxAttempts = 20;

  const interval = setInterval(() => {
    const footer = document.querySelector("footer");
    if (footer) {
      footer.innerHTML =
        "Copyright 2024 - 2025 © ScaDS.AI Dresden/Leipzig - All rights reserved.";
      footer.style.backgroundColor = "var(--body-background-fill)";
      footer.style.color = "#888";
      footer.style.padding = "10px";
      footer.style.textAlign = "center";
      clearInterval(interval); // Stop checking
    }

    attempts++;
    if (attempts >= maxAttempts) {
      clearInterval(interval); // Prevent infinite loop
      console.warn("Footer not found after multiple attempts.");
    }
  }, 100);

  window.toggleTheme = function () {
    let body = document.body;
    if (body.classList.contains('dark')) {
      body.classList.remove('dark');
      localStorage.setItem('theme', 'light');
    } else {
      body.classList.add('dark');
      localStorage.setItem('theme', 'dark');
    }
  };


  
  // On load, apply saved theme
  window.addEventListener("load", () => {
    const savedTheme = localStorage.getItem('theme');
    if (savedTheme === 'dark') {
      document.body.classList.add('dark');
    }
  });
  
})();