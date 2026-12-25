CREATE(Nolan:Person{name:"Christopher Nolan", born:1970})

CREATE(Leo:Person{name:"Leonardo DiCaprio", born:1974})

CREATE(Matthew:Person{name:"Matthew McConaughey", born:1969})


CREATE(Inception:Movie{title:"Inception", released:2010})

CREATE(Interstellar:Movie{title:"Interstellar", released:2014})


MATCH (n:Person {name: "Christopher Nolan"})
MATCH (m:Movie {title: "Inception"})
MERGE (n)-[:DIRECTED]->(m)
RETURN n, m;


MATCH (n:Person {name: "Christopher Nolan"})
MATCH (m:Movie {title: "Interstellar"})
MERGE (n)-[:DIRECTED]->(m)
RETURN n, m;


MATCH (leo:Person {name: "Leonardo DiCaprio"})
MATCH (movie:Movie {title: "Inception"})
MERGE (leo)-[:ACTED_IN]->(movie)
RETURN leo, movie;


MATCH (matthew:Person {name: "Matthew McConaughey"})
MATCH (movie:Movie {title: "Interstellar"})
MERGE (matthew)-[:ACTED_IN]->(movie)
RETURN matthew, movie;
