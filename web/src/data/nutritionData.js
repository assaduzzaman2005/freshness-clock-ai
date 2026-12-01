// Nutrition, Health Roles, Storage Tips & Spoilage Risk Database (per 100g)
export const NUTRITION_DB = {
  Apple: {
    emoji: "🍎",
    calories: 52,
    carbs: "14g",
    fiber: "2.4g",
    sugarBase: 10.4,
    vitaminCBase: 4.6,
    vitamins: ["Vitamin C", "Vitamin B6", "Vitamin K"],
    minerals: [
      { name: "Potassium", value: "107 mg", role: "Supports heart & blood pressure" },
      { name: "Magnesium", value: "5 mg", role: "Helps nerve & muscle function" },
      { name: "Calcium", value: "6 mg", role: "Maintains bone strength" },
    ],
    maxShelfHoursAt4C: 336, // ~14 days
    smoothieTip: "Make spiced apple compote, oatmeal topping, or baked apple chips.",
    storageTip: "Store in the fridge crisper drawer away from leafy greens to keep crisp.",
    spoilageRisk:
      "Rotten apples can harbor mold toxins (such as patulin) and harmful bacteria that may trigger food poisoning, nausea, or stomach cramps.",
  },
  Banana: {
    emoji: "🍌",
    calories: 89,
    carbs: "23g",
    fiber: "2.6g",
    sugarBase: 12.2,
    vitaminCBase: 8.7,
    vitamins: ["Vitamin B6", "Vitamin C", "Folate"],
    minerals: [
      { name: "Potassium", value: "358 mg", role: "Prevents cramps & aids heart health" },
      { name: "Magnesium", value: "27 mg", role: "Supports energy & recovery" },
      { name: "Manganese", value: "0.3 mg", role: "Boosts metabolism & bone health" },
    ],
    maxShelfHoursAt4C: 144, // ~6 days
    smoothieTip: "Blend into a banana-oat smoothie, pancakes, or freeze for banana bread.",
    storageTip: "Keep at room temperature until ripe, then refrigerate to slow browning.",
    spoilageRisk:
      "Over-fermented or moldy bananas can cause digestive upset, bloating, or bacterial foodborne illness. Avoid eating if mushy, sour, or leaking.",
  },
  Orange: {
    emoji: "🍊",
    calories: 47,
    carbs: "12g",
    fiber: "2.4g",
    sugarBase: 9.4,
    vitaminCBase: 53.2,
    vitamins: ["Vitamin C", "Vitamin A", "Folate (B9)"],
    minerals: [
      { name: "Potassium", value: "181 mg", role: "Regulates hydration & heart rhythm" },
      { name: "Calcium", value: "40 mg", role: "Strengthens bones & teeth" },
      { name: "Magnesium", value: "10 mg", role: "Supports immune & nerve health" },
    ],
    maxShelfHoursAt4C: 360, // ~15 days
    smoothieTip: "Squeeze into fresh citrus juice, marmalade, or zesty salad dressing.",
    storageTip: "Keep in a breathable mesh bag inside the refrigerator for maximum freshness.",
    spoilageRisk:
      "Spoiled citrus often grows green/white mold (Penicillium) that can cause allergic reactions, stomach pain, or food poisoning.",
  },
};

/**
 * Computes dynamic nutrition based on freshness score.
 * If spoiled, returns reference fresh values alongside a clear warning flag.
 */
export function getDynamicNutrition(fruitName, freshnessScore) {
  const base = NUTRITION_DB[fruitName] || NUTRITION_DB.Apple;
  const isSpoiled = freshnessScore < 40;
  const ageRatio = isSpoiled ? 0 : (100 - freshnessScore) / 100;

  const vitaminC = Math.max(0.5, base.vitaminCBase * (1 - ageRatio * 0.55)).toFixed(1);
  const sugar = (base.sugarBase * (1 + ageRatio * 0.28)).toFixed(1);

  let sugarAlert = null;
  if (!isSpoiled && freshnessScore < 75) {
    sugarAlert =
      "Ripening stage: Natural sugar concentration is rising. Moderate intake is advised for diabetic individuals.";
  }

  return {
    ...base,
    isSpoiled,
    dynamicVitaminC: `${vitaminC} mg`,
    dynamicSugar: `${sugar} g`,
    sugarAlert,
  };
}
